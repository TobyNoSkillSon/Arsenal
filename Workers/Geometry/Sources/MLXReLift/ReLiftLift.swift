// SPDX-License-Identifier: MIT
// ReLift's lift and the corrector's inputs (relift/rays.py, relift/features.py, relift/infer.py), on the CPU in float32:
// tracked pixels are lifted along their camera rays at the sampled depth; unobserved cells are filled by linear
// interpolation between observed frames; 14 features per cell feed the corrector.
import Foundation

public enum ReLiftLift {
    /// A cell is observed when the tracker's visibility exceeds this and its range is valid (`infer.VIS_GATE`).
    public static let visibilityGate: Float = 0.85
    /// The network works in units of 10 % of the reference median depth (`features.S`).
    public static let featureScale: Float = 10
    /// The gap-length feature saturates at this many frames (`features.GAP_CAP`).
    public static let gapCap: Float = 40

    /// Row-major 4x4 `P_t @ inv(P_0)` for camera-from-world poses: every pose relative to the reference camera.
    public static func relativePoses(_ poses: [[Float]]) -> [[Float]] {
        guard let p0 = poses.first else { return [] }
        var inv0 = [Float](repeating: 0, count: 16)
        for i in 0..<3 {
            for j in 0..<3 { inv0[i * 4 + j] = p0[j * 4 + i] }
            inv0[i * 4 + 3] = -(0..<3).reduce(Float(0)) { $0 + p0[$1 * 4 + i] * p0[$1 * 4 + 3] }
        }
        inv0[15] = 1
        return poses.map { p in
            var out = [Float](repeating: 0, count: 16)
            for i in 0..<4 { for j in 0..<4 { out[i * 4 + j] = (0..<4).reduce(Float(0)) { $0 + p[i * 4 + $1] * inv0[$1 * 4 + j] } } }
            return out
        }
    }

    public struct Rays {
        /// `[T * 3]` camera centres, `[T * N * 3]` unit directions, `[T * N]` ranges along the ray (0 = invalid).
        public var origin: [Float], direction: [Float], distance: [Float]
    }

    /// `build_rays` for N tracks: `tracks` `[T * N * 2]` (x, y pixels), `depth` `[T * H * W]`, row-major 3x3 intrinsics and
    /// 4x4 camera-from-world poses per frame. Depth is read at the nearest pixel, clamped to the border.
    public static func rays(tracks: [Float], count n: Int, depth: [Float], height h: Int, width w: Int, intrinsics: [[Float]], poses: [[Float]]) -> Rays {
        let t = poses.count
        let rel = relativePoses(poses)
        var origin = [Float](repeating: 0, count: t * 3)
        var direction = [Float](repeating: 0, count: t * n * 3), distance = [Float](repeating: 0, count: t * n)
        for f in 0..<t {
            let p = rel[f], k = intrinsics[f]
            // Rwc = R^T, origin = -R^T t
            for i in 0..<3 { origin[f * 3 + i] = -(0..<3).reduce(Float(0)) { $0 + p[$1 * 4 + i] * p[$1 * 4 + 3] } }
            let fx = k[0], fy = k[4], cx = k[2], cy = k[5]
            let plane = f * h * w
            for j in 0..<n {
                let x = tracks[(f * n + j) * 2], y = tracks[(f * n + j) * 2 + 1]
                guard x.isFinite, y.isFinite else { continue }
                // grid_sample(nearest, border, align_corners=True)
                let ix = Int(Swift.min(Swift.max(x, 0), Float(w - 1)).rounded(.toNearestOrEven))
                let iy = Int(Swift.min(Swift.max(y, 0), Float(h - 1)).rounded(.toNearestOrEven))
                let z = depth[plane + iy * w + ix]
                let xc = (x - cx) / fx, yc = (y - cy) / fy
                let norm = Swift.max((xc * xc + yc * yc + 1).squareRoot(), 1e-12)
                let dc = [xc / norm, yc / norm, 1 / norm]
                let r = z * (xc * xc + yc * yc + 1).squareRoot()
                guard r.isFinite else { continue }
                distance[f * n + j] = r
                for i in 0..<3 {
                    let v = (0..<3).reduce(Float(0)) { $0 + p[$1 * 4 + i] * dc[$1] }
                    direction[(f * n + j) * 3 + i] = v.isFinite ? v : 0
                }
            }
        }
        return Rays(origin: origin, direction: direction, distance: distance)
    }

    /// The median of the valid (positive, finite) depths of the reference frame: one scale per clip.
    public static func scale(referenceDepth: [Float]) -> Float {
        var values = referenceDepth.filter { $0 > 0 && $0.isFinite }
        guard !values.isEmpty else { return 1 }
        values.sort()
        // torch.median returns the lower of the two middle values
        return Swift.max(values[(values.count - 1) / 2], 1e-6)
    }

    /// Inputs of one corrector pass over `groups` (each a list of track indices of equal length G).
    public struct Batch {
        public let groups: Int, frames: Int, padded: Int, tracks: Int
        /// `[B * Tp * G * 14]` features, `[B * G * 3]` anchors, `[B * Tp * G * 3]` initialised trajectories (normalised
        /// units), `[B * T * G]` observed flags.
        public var features: [Float], anchor: [Float], start: [Float], observed: [Bool]
    }

    /// `predict_dense`'s per-batch preparation: observation mask, normalised lift, padding to whole chunks,
    /// `interp_init` and `features_clean`.
    public static func batch(_ rays: Rays, visibility: [Float], frames t: Int, count n: Int, groups: [[Int]], chunk: Int, scale: Float) -> Batch {
        let b = groups.count, g = groups.first?.count ?? 0, tp = (t + chunk - 1) / chunk * chunk
        var feats = [Float](repeating: 0, count: b * tp * g * 14), anchor = [Float](repeating: 0, count: b * g * 3)
        var start = [Float](repeating: 0, count: b * tp * g * 3), observed = [Bool](repeating: false, count: b * t * g)
        let o = (0..<tp).map { f -> [Float] in
            let s = Swift.min(f, t - 1); return (0..<3).map { rays.origin[s * 3 + $0] / scale }
        }
        var y = [Float](repeating: 0, count: tp * 3), ray = [Float](repeating: 0, count: tp * 3), obs = [Bool](repeating: false, count: tp)
        for (bi, group) in groups.enumerated() {
            for (gi, track) in group.enumerated() {
                for f in 0..<tp {
                    obs[f] = false
                    for i in 0..<3 { y[f * 3 + i] = 0; ray[f * 3 + i] = 0 }
                    guard f < t else { continue }
                    let r = rays.distance[f * n + track]
                    let v = visibility[f * n + track]
                    obs[f] = f == 0 || (v > visibilityGate && r > 0)
                    observed[(bi * t + f) * g + gi] = obs[f]
                    guard obs[f] else { continue }
                    for i in 0..<3 {
                        let d = rays.direction[(f * n + track) * 3 + i]
                        y[f * 3 + i] = (rays.origin[f * 3 + i] + d * r) / scale
                        ray[f * 3 + i] = d
                    }
                }
                let track = features(y: y, ray: ray, observed: obs, origin: o)
                for i in 0..<3 { anchor[(bi * g + gi) * 3 + i] = track.anchor[i] }
                for f in 0..<tp {
                    let cell = (bi * tp + f) * g + gi
                    for i in 0..<14 { feats[cell * 14 + i] = track.features[f * 14 + i] }
                    for i in 0..<3 { start[cell * 3 + i] = track.start[f * 3 + i] }
                }
            }
        }
        return Batch(groups: b, frames: t, padded: tp, tracks: g, features: feats, anchor: anchor, start: start, observed: observed)
    }

    /// `interp_init` and `features_clean` for one track of Tp frames: `y`, `ray` `[Tp * 3]` (zero where unobserved),
    /// `origin` the camera centres (normalised). Returns the 14 features per frame, the initialised trajectory and the
    /// anchor (its first frame).
    public static func features(y: [Float], ray: [Float], observed obs: [Bool], origin o: [[Float]]) -> (features: [Float], start: [Float], anchor: [Float]) {
        let tp = obs.count
        var x = [Float](repeating: 0, count: tp * 3), gap = [Int](repeating: 0, count: tp)
        interpolate(y, observed: obs, into: &x, gap: &gap)
        let a = Array(x[0..<3])
        var f = [Float](repeating: 0, count: tp * 14)
        for t in 0..<tp {
            let of: Float = obs[t] ? 1 : 0
            var p = t * 14
            for i in 0..<3 { f[p] = (x[t * 3 + i] - a[i]) * featureScale; p += 1 }
            for i in 0..<3 { f[p] = (y[t * 3 + i] - a[i]) * featureScale * of; p += 1 }
            f[p] = of; p += 1
            f[p] = Swift.min(Float(gap[t]), gapCap) / gapCap; p += 1
            for i in 0..<3 { f[p] = ray[t * 3 + i] * of; p += 1 }
            for i in 0..<3 { f[p] = (o[t][i] - o[0][i]) * featureScale; p += 1 }
        }
        return (f, x, a)
    }

    /// `interp_init` for one track: `y` `[T * 3]` (zero where unobserved; frame 0 observed) -> linear interpolation between
    /// observed frames, held at the ends, and the distance in frames to the nearest observed frame.
    public static func interpolate(_ y: [Float], observed obs: [Bool], into x: inout [Float], gap: inout [Int]) {
        let t = obs.count
        var last = [Int](repeating: -1, count: t), next = [Int](repeating: t, count: t)
        var l = -1
        for f in 0..<t { if obs[f] { l = f }; last[f] = l }
        var nx = t
        for f in stride(from: t - 1, through: 0, by: -1) { if obs[f] { nx = f }; next[f] = nx }
        for f in 0..<t {
            let hasNext = next[f] < t
            let li = Swift.min(Swift.max(last[f], 0), t - 1), ni = Swift.min(Swift.max(next[f], 0), t - 1)
            let w = Float(f - li) / Float(Swift.max(ni - li, 1))
            for i in 0..<3 {
                x[f * 3 + i] = hasNext ? (1 - w) * y[li * 3 + i] + w * y[ni * 3 + i] : y[li * 3 + i]
            }
            gap[f] = Swift.min(f - last[f], hasNext ? next[f] - f : 10 * t)
        }
    }

    /// A deterministic shuffle of `values` (SplitMix64 + Fisher-Yates); the makers shuffle with a seeded CUDA generator.
    public static func shuffled(_ values: [Int], seed: UInt64 = 0) -> [Int] {
        var state = seed &+ 0x9E37_79B9_7F4A_7C15
        func next() -> UInt64 {
            state = state &+ 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        var out = values
        if out.count > 1 {
            for i in stride(from: out.count - 1, to: 0, by: -1) {
                let j = Int(next() % UInt64(i + 1))
                out.swapAt(i, j)
            }
        }
        return out
    }

    /// Cuts shuffled track indices into passes of at most `batch` groups of `group`; the last pass is filled by repeating
    /// its own tracks, as `predict_dense` does.
    public static func passes(_ order: [Int], group: Int, batch: Int) -> [[[Int]]] {
        var out: [[[Int]]] = []
        for s in stride(from: 0, to: order.count, by: group * batch) {
            var sel = Array(order[s..<Swift.min(s + group * batch, order.count)])
            let nb = Swift.max(1, (sel.count + group - 1) / group)
            let need = nb * group - sel.count
            let base = sel
            for i in 0..<need { sel.append(base[i % base.count]) }
            out.append((0..<nb).map { Array(sel[($0 * group)..<(($0 + 1) * group)]) })
        }
        return out
    }
}
