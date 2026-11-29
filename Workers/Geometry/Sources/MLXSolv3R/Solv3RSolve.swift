// SPDX-License-Identifier: Apache-2.0
// The offline solve of examples/offline.py and the export of solv3r/export.py.
import Foundation
import MLX

public enum Solv3RStop: Equatable, Sendable {
    /// Stop once one call changes the state by less than `tolerance` (relative L2), after at least `minCalls` and at
    /// most `maxCalls` calls. The paper's adaptive mode: tolerance 0.02, 4...64 calls.
    case adaptive(tolerance: Double, minCalls: Int, maxCalls: Int)
    /// Exactly `calls` calls (the paper's fixed mode: 16, DéjàView's budget).
    case fixed(calls: Int)
    public static let paperAdaptive = Solv3RStop.adaptive(tolerance: 0.02, minCalls: 4, maxCalls: 64)
}

public struct Solv3RSolve {
    public var state: MLXArray
    /// Relative state change `||z_t - z_{t-1}|| / ||z_{t-1}||` of every call made.
    public var changes: [Double]
    public var calls: Int { changes.count }
    public var converged: Bool
}

extension Solv3RNetwork {
    /// Solves from the start state (the encodings) or from `state`. `checkpoint` runs before every call.
    public func solve(_ ctx: Solv3RContext, stop: Solv3RStop, state: MLXArray? = nil, checkpoint: (Int, Double?) throws -> Void = { _, _ in }) rethrows -> Solv3RSolve {
        var z = state ?? ctx.x0
        var changes: [Double] = []
        let limit: Int
        switch stop {
        case .adaptive(_, _, let maxCalls): limit = maxCalls
        case .fixed(let calls): limit = calls
        }
        for call in 1...max(1, limit) {
            try checkpoint(call, changes.last)
            let next = step(z, ctx)
            let zf = z.asType(.float32)
            let change = sqrt((next.asType(.float32) - zf).square().sum()) / maximum(sqrt(zf.square().sum()), MLXArray(Float(1e-9)))
            eval(next, change)
            changes.append(Double(change.item(Float.self)))
            z = next
            if case .adaptive(let tolerance, let minCalls, _) = stop, call >= minCalls, changes.last! < tolerance {
                return Solv3RSolve(state: z, changes: changes, converged: true)
            }
        }
        if case .fixed = stop { return Solv3RSolve(state: z, changes: changes, converged: true) }
        return Solv3RSolve(state: z, changes: changes, converged: false)
    }
}

public enum Solv3RExport {
    /// numpy's default (linear) quantile of `values` at `q` in [0, 1].
    public static func quantile(_ values: [Float], _ q: Double) -> Float {
        precondition(!values.isEmpty)
        let sorted = values.sorted()
        let position = q * Double(sorted.count - 1)
        let lower = Int(position.rounded(.down)), upper = min(lower + 1, sorted.count - 1)
        let t = Float(position - Double(lower))
        return sorted[lower] + (sorted[upper] - sorted[lower]) * t
    }

    /// The most confident `keep` fraction of one view's usable pixels (export.py `confident_points` with a validity
    /// mask: the quantile is taken over usable pixels only). A pixel is usable when its point and confidence are finite
    /// and, if `depth` is given, its depth is finite and positive. Returns the chosen indices and the usable count.
    public static func confidentIndices(points: [Float], confidence: [Float], depth: [Float]? = nil, keep: Double) -> (indices: [Int], valid: Int) {
        let usable = confidence.indices.filter { i in
            confidence[i].isFinite && points[3 * i].isFinite && points[3 * i + 1].isFinite && points[3 * i + 2].isFinite
                && depth.map { $0[i].isFinite && $0[i] > 0 } ?? true
        }
        guard !usable.isEmpty else { return ([], 0) }
        let threshold = quantile(usable.map { confidence[$0] }, 1 - keep)
        return (usable.filter { confidence[$0] >= threshold }, usable.count)
    }

    /// Binary little-endian PLY with float x, y, z and uchar red, green, blue (export.py `write_ply`).
    public static func plyData(xyz: [Float], rgb: [UInt8]) -> Data {
        precondition(xyz.count % 3 == 0 && rgb.count == xyz.count)
        let n = xyz.count / 3
        var data = Data(
            ("ply\nformat binary_little_endian 1.0\nelement vertex \(n)\n"
                + "property float x\nproperty float y\nproperty float z\n"
                + "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").utf8)
        data.reserveCapacity(data.count + n * 15)
        xyz.withUnsafeBufferPointer { p in
            rgb.withUnsafeBufferPointer { c in
                var record = [UInt8](repeating: 0, count: 15)
                for i in 0..<n {
                    for a in 0..<3 {
                        let bits = p[3 * i + a].bitPattern.littleEndian
                        record[4 * a] = UInt8(bits & 255); record[4 * a + 1] = UInt8((bits >> 8) & 255)
                        record[4 * a + 2] = UInt8((bits >> 16) & 255); record[4 * a + 3] = UInt8(bits >> 24)
                    }
                    record[12] = c[3 * i]; record[13] = c[3 * i + 1]; record[14] = c[3 * i + 2]
                    data.append(contentsOf: record)
                }
            }
        }
        return data
    }

    /// Evenly spaced subset of `count` items keeping at most `limit` (deterministic, first item kept).
    public static func thinned(_ count: Int, limit: Int) -> [Int] {
        guard count > limit, limit > 0 else { return Array(0..<count) }
        return (0..<limit).map { Int((Double($0) * Double(count) / Double(limit)).rounded(.down)) }
    }
}
