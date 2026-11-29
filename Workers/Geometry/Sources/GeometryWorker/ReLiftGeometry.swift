// SPDX-License-Identifier: MIT
import Foundation
import IntegrationKit
import MLX
import MLXSolv3R
import ArsenalWire

/// ReLift's geometry front end: Solv3R's depth and cameras of every frame. A clip is solved in windows of at most
/// `window` frames that all start with frame 0, so every window's world is the first camera; each later window is
/// brought to the first window's scale by the median depth of frame 0, which both windows see.
enum ReLiftGeometry {
    struct Result {
        /// `[T * H * W]` z-depth of every pixel in its own camera (relative scale).
        var depth: [Float]
        /// Row-major 4x4 camera-from-world (world = the first camera) and 3x3 intrinsics in grid pixels (integer pixel
        /// centres), per frame.
        var poses: [[Float]], intrinsics: [[Float]]
        /// Solver calls per window.
        var calls: [Int]
    }

    /// Frame indices of each window: `0..<window`, then frame 0 with the next `window - 1` frames, and so on.
    static func windows(frames t: Int, window: Int) -> [[Int]] {
        precondition(window >= 2)
        var out = [Array(0..<Swift.min(window, t))]
        var next = out[0].count
        while next < t {
            let end = Swift.min(next + window - 1, t)
            out.append([0] + Array(next..<end))
            next = end
        }
        return out
    }

    /// Inverse of a rigid row-major 4x4.
    static func rigidInverse(_ m: [Double]) -> [Double] {
        var out = [Double](repeating: 0, count: 16)
        for i in 0..<3 {
            for j in 0..<3 { out[i * 4 + j] = m[j * 4 + i] }
            out[i * 4 + 3] = -(0..<3).reduce(0) { $0 + m[$1 * 4 + i] * m[$1 * 4 + 3] }
        }
        out[15] = 1
        return out
    }

    static func multiply(_ a: [Double], _ b: [Double]) -> [Double] {
        (0..<16).map { e in (0..<4).reduce(0) { $0 + a[(e / 4) * 4 + $1] * b[$1 * 4 + e % 4] } }
    }

    static func median(_ values: [Float]) -> Float? {
        let v = values.filter { $0 > 0 && $0.isFinite }.sorted()
        return v.isEmpty ? nil : v[(v.count - 1) / 2]
    }

    /// `frames`: `[T, H, W, 3]` RGB in 0...1 at Solv3R's model size.
    static func solve(
        _ network: Solv3RNetwork, frames: MLXArray, window: Int, stop: Solv3RStop, checkpoint: () throws -> Void,
        progress: (Double) -> Void
    ) throws -> Result {
        let t = frames.dim(0), h = frames.dim(1), w = frames.dim(2), pixels = h * w
        var depth = [Float](repeating: 0, count: t * pixels)
        var poses = [[Float]](repeating: [], count: t), intrinsics = [[Float]](repeating: [], count: t)
        var calls: [Int] = [], reference: Float?
        let groups = windows(frames: t, window: window)
        for (index, group) in groups.enumerated() {
            try checkpoint()
            let batch = frames.take(MLXArray(group.map(Int32.init)), axis: 0)
            let tokens = try network.encodeImages(batch, checkpoint: checkpoint)
            let ctx = network.context(tokens: tokens, height: h, width: w)
            let solved = try network.solve(ctx, stop: stop) { _, _ in try checkpoint() }
            let out = try network.decode(solved.state, ctx, checkpoint: checkpoint)
            calls.append(solved.calls)
            let encodings = out.poseEncoding.asType(.float32).asArray(Float.self)
            guard encodings.count == 9 * group.count, encodings.allSatisfy(\.isFinite) else {
                throw WorkerFailure(code: "invalid_model_output", message: "Solv3R returned non-finite cameras.")
            }
            let cameras = (0..<group.count).map {
                Solv3RCamera(poseEncoding: encodings[(9 * $0)..<(9 * $0 + 9)].map(Double.init), height: h, width: w)
            }
            // Cameras relative to the window's first view (frame 0), then z-depth of each pixel's point in its own camera.
            let base = rigidInverse(cameras[0].c2w.flatMap { $0 })
            let relative = cameras.map { multiply(base, $0.c2w.flatMap { $0 }) }
            let world = cameras.map { $0.c2w.flatMap { $0 } }
            var zs: [[Float]] = []
            for v in 0..<group.count {
                let c = world[v]
                let axis = MLXArray([Float(c[2]), Float(c[6]), Float(c[10])]), origin = MLXArray([Float(c[3]), Float(c[7]), Float(c[11])])
                let z = ((out.points[v].asType(.float32) - origin) * axis).sum(axis: -1)
                zs.append(z.asArray(Float.self))
            }
            guard let frame0 = median(zs[0]) else {
                throw WorkerFailure(code: "invalid_model_output", message: "Solv3R returned no valid depth for the first frame.")
            }
            let s = reference.map { $0 / frame0 } ?? 1
            if reference == nil { reference = frame0 }
            for (v, frame) in group.enumerated() where index == 0 || v > 0 {
                for p in 0..<pixels { depth[frame * pixels + p] = zs[v][p] * s }
                var c2w = relative[v]
                for i in 0..<3 { c2w[i * 4 + 3] *= Double(s) }
                poses[frame] = rigidInverse(c2w).map(Float.init)
                let k = cameras[v].k
                // Solv3R's principal point is the image centre in pixel-edge units; tracks use integer pixel centres.
                intrinsics[frame] = [Float(k[0][0]), 0, Float(k[0][2] - 0.5), 0, Float(k[1][1]), Float(k[1][2] - 0.5), 0, 0, 1]
            }
            Memory.clearCache()
            progress(Double(index + 1) / Double(groups.count))
        }
        return Result(depth: depth, poses: poses, intrinsics: intrinsics, calls: calls)
    }
}
