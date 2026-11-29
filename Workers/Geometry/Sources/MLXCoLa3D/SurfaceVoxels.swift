// SPDX-License-Identifier: MIT
import Foundation

/// The voxel set of o-voxel's `mesh_to_flexible_dual_grid` (CPU `intersect_qef`): for each triangle and each axis, scan
/// lines along the grid's edges; every edge crossing marks the 2×2 voxels around it. CoLa3D voxelizes the decoded scene
/// mesh this way at 1024³ in the canonical [-0.5, 0.5]³ box before Utonia reads it. The QEF dual-vertex solve that
/// follows in o-voxel only moves vertices inside these voxels, so it is not needed for the voxel set.
public enum SurfaceVoxels {
    /// vertices [V*3] in world units, faces [F*3]. Returns unique voxel indices [n*3] in discovery order.
    public static func voxelize(vertices: [Float], faces: [Int32], resolution: Int = 1024, aabbMin: Float = -0.5, aabbMax: Float = 0.5) -> [Int32] {
        let size = (aabbMax - aabbMin) / Float(resolution) // float32, as torch computes voxel_size
        var seen = Set<Int64>(), out = [Int32]()
        @inline(__always) func mark(_ c: (Int, Int, Int)) {
            let key = Int64(c.0) << 42 | Int64(c.1) << 21 | Int64(c.2)
            if seen.insert(key).inserted { out.append(Int32(c.0)); out.append(Int32(c.1)); out.append(Int32(c.2)) }
        }
        @inline(__always) func lerp(_ a: Double, _ b: Double, _ t: Double, _ va: (Double, Double), _ vb: (Double, Double)) -> (Double, Double) {
            if a == b { return va }
            let alpha = (t - a) / (b - a)
            return ((1 - alpha) * va.0 + alpha * vb.0, (1 - alpha) * va.1 + alpha * vb.1)
        }
        @inline(__always) func clamp(_ v: Int, _ hi: Int) -> Int { Swift.min(Swift.max(v, 0), hi - 1) }
        let vs = Double(size), r = resolution
        for f in 0..<(faces.count / 3) {
            // vertices - aabb[0] in float32
            @inline(__always) func corner(_ k: Int) -> SIMD3<Float> {
                let v = Int(faces[3 * f + k])
                return SIMD3(vertices[3 * v], vertices[3 * v + 1], vertices[3 * v + 2]) - aabbMin
            }
            let tri = (corner(0), corner(1), corner(2))
            for ax2 in 0..<3 {
                let ax0 = (ax2 + 1) % 3, ax1 = (ax2 + 2) % 3
                // (x, y, z) := (ax0, ax1, ax2), sorted by y (three elements, no allocation)
                typealias P = (x: Double, y: Double, z: Double)
                func project(_ p: SIMD3<Float>) -> P { (Double(p[ax0]), Double(p[ax1]), Double(p[ax2])) }
                var a = project(tri.0), b = project(tri.1), c = project(tri.2)
                if b.y < a.y { swap(&a, &b) }
                if c.y < b.y { swap(&b, &c) }
                if b.y < a.y { swap(&a, &b) }
                let t = (a, b, c)
                let start = clamp(Int(t.0.y / vs), r), mid = clamp(Int(t.1.y / vs), r), end = clamp(Int(t.2.y / vs), r)
                func half(_ rowStart: Int, _ rowEnd: Int, _ t0: (x: Double, y: Double, z: Double), _ t1: (x: Double, y: Double, z: Double), _ t2: (x: Double, y: Double, z: Double))
                {
                    guard rowStart < rowEnd else { return }
                    for yIdx in rowStart..<rowEnd {
                        let y = Double(Float(yIdx + 1) * size)
                        var t3 = lerp(t0.y, t1.y, y, (t0.x, t0.z), (t1.x, t1.z))
                        var t4 = lerp(t0.y, t2.y, y, (t0.x, t0.z), (t2.x, t2.z))
                        if t3.0 > t4.0 { swap(&t3, &t4) }
                        let lineStart = clamp(Int(t3.0 / vs), r), lineEnd = clamp(Int(t4.0 / vs), r)
                        guard lineStart < lineEnd else { continue }
                        for xIdx in lineStart..<lineEnd {
                            let x = Double(Float(xIdx + 1) * size)
                            let z = lerp(t3.0, t4.0, x, (t3.1, 0), (t4.1, 0)).0
                            let zIdx = Int(z / vs)
                            guard zIdx >= 0, zIdx < r else { continue }
                            for dx in 0..<2 {
                                for dy in 0..<2 {
                                    var c = SIMD3<Int>.zero
                                    c[ax0] = xIdx + dx; c[ax1] = yIdx + dy; c[ax2] = zIdx
                                    mark((c.x, c.y, c.z))
                                }
                            }
                        }
                    }
                }
                half(start, mid, t.0, t.1, t.2)
                half(mid, end, t.2, t.1, t.0)
            }
        }
        return out
    }
}
