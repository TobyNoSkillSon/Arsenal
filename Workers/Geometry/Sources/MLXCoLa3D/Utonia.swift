// SPDX-License-Identifier: MIT
import Foundation
import MLX
import MLXFast
import MLXTrellis

/// One level of Utonia's point hierarchy.
struct UtoniaLevel {
    var grid: [Int32] // [n*3] integer grid coordinates (unique)
    var coord: MLXArray // [n, 3] float32 world coordinates (RoPE positions)
    var feat: MLXArray // [n, C] float16
    var orders: [MLXArray] = [] // per serialization curve: serialized position → point
    var inverses: [MLXArray] = [] // per curve: point → serialized position
    var map: NeighborMap27?
    var count: Int { grid.count / 3 }

    mutating func serialize(_ curves: [UtoniaOrder]) {
        var maxCoordinate = 0
        for v in grid { maxCoordinate = Swift.max(maxCoordinate, Int(v)) }
        let depth = UtoniaSerialization.depth(maxCoordinate: maxCoordinate)
        orders = []; inverses = []
        for curve in curves {
            let order = UtoniaSerialization.order(curve, grid: grid, depth: depth)
            var inverse = [Int32](repeating: 0, count: order.count)
            for (position, point) in order.enumerated() { inverse[Int(point)] = Int32(position) }
            orders.append(MLXArray(order)); inverses.append(MLXArray(inverse))
        }
        var withBatch = [Int32](); withBatch.reserveCapacity(count * 4)
        for i in 0..<count { withBatch.append(0); withBatch.append(grid[3 * i]); withBatch.append(grid[3 * i + 1]); withBatch.append(grid[3 * i + 2]) }
        map = NeighborMap27(MLXArray(withBatch).reshaped([count, 4]))
    }
}

/// Utonia: Pointcept's PointTransformerV3 encoder (enc_mode, no shuffled orders), as CoLa3D's `forward_level4` calls it
/// on the voxels of the decoded scene mesh. Returns the bottleneck (stage 4) features and their grid coordinates.
public final class Utonia {
    let w: TrellisWeights
    public let config: UtoniaConfig
    /// Patches attended per GPU call (bounds the [patches, heads, P, P] score tensor).
    public var patchesPerCall = 64
    public init(weights: TrellisWeights, config: UtoniaConfig) { w = weights; self.config = config }

    func lin(_ name: String, _ x: MLXArray) -> MLXArray { CoLa3DOps.linear(w, name, x) }
    func ln(_ name: String, _ x: MLXArray) -> MLXArray { CoLa3DOps.layerNorm(w, name, x, eps: 1e-5) }

    /// `_transform_direct`: coord = index·0.01 shifted so x and y are centred and z starts at 0; feat = [coord, 0 colour, 0 normal].
    static func directInput(_ voxels: [Int32]) -> (coord: [Float], feat: [Float]) {
        let n = voxels.count / 3
        var lo = [Float](repeating: .infinity, count: 3), hi = [Float](repeating: -.infinity, count: 3)
        var coord = [Float](repeating: 0, count: n * 3)
        for i in 0..<n * 3 {
            let v = Float(voxels[i]) * 0.01
            coord[i] = v; lo[i % 3] = Swift.min(lo[i % 3], v); hi[i % 3] = Swift.max(hi[i % 3], v)
        }
        let shift = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]
        var feat = [Float](repeating: 0, count: n * 9)
        for i in 0..<n {
            for a in 0..<3 { coord[3 * i + a] -= shift[a]; feat[9 * i + a] = coord[3 * i + a] }
        }
        return (coord, feat)
    }

    /// Point3DRoPE (base 10): per axis chunk of headDim/3, angles coord·inv_freq repeated twice, rotate_half within the chunk.
    func ropeTables(_ coord: MLXArray, headDim: Int) -> (cos: MLXArray, sin: MLXArray) {
        let chunk = headDim / 3
        let inv = MLXArray(stride(from: 0, to: chunk, by: 2).map { Float(1 / Foundation.pow(10.0, Double($0) / Double(chunk))) })
        var parts: [MLXArray] = []
        for a in 0..<3 {
            let e = coord[0..., a..<(a + 1)] * inv.reshaped([1, -1])
            parts.append(MLX.concatenated([e, e], axis: -1))
        }
        let emb = MLX.concatenated(parts, axis: -1) // [n, headDim]
        return (MLX.cos(emb).expandedDimensions(axis: 1), MLX.sin(emb).expandedDimensions(axis: 1)) // [n, 1, headDim]
    }
    func rotateHalfChunks(_ x: MLXArray, headDim: Int) -> MLXArray {
        let chunk = headDim / 3, half = chunk / 2
        var parts: [MLXArray] = []
        for a in 0..<3 {
            let s = a * chunk
            parts.append(-x[.ellipsis, (s + half)..<(s + chunk)]); parts.append(x[.ellipsis, s..<(s + half)])
        }
        return MLX.concatenated(parts, axis: -1)
    }

    /// SerializedAttention with Flash-style patches: P consecutive points in curve order attend to each other; when n > P
    /// and P does not divide n, the last patch is the final P points and only its last n mod P outputs are kept.
    func attention(_ level: UtoniaLevel, block i: Int, stage s: Int, x: MLXArray) -> MLXArray {
        let pre = "enc.enc\(s).block\(i).attn.", c = config.channels[s], h = config.heads[s], d = c / h, n = level.count
        let curve = i % config.orders.count
        let order = level.orders[curve]
        let qkv = lin(pre + "qkv", x).take(order, axis: 0).reshaped([n, 3, h, d])
        let (cosT, sinT) = ropeTables(level.coord.take(order, axis: 0), headDim: d)
        func rope(_ t: MLXArray) -> MLXArray {
            let f = t.asType(.float32)
            return (f * cosT + rotateHalfChunks(f, headDim: d) * sinT).asType(.float16)
        }
        let q = rope(qkv[0..., 0]), k = rope(qkv[0..., 1]), v = qkv[0..., 2]
        let p = config.patch
        let out: MLXArray
        if n <= p {
            out = CoLa3DOps.attention(q, k, v)
        } else {
            let full = n / p, rem = n % p
            var windows: [MLXArray] = []
            func attend(_ start: Int, _ count: Int) -> MLXArray { // count patches starting at patch `start`
                let qs = q[(start * p)..<((start + count) * p)].reshaped([count, p, h, d]).transposed(0, 2, 1, 3)
                let ks = k[(start * p)..<((start + count) * p)].reshaped([count, p, h, d]).transposed(0, 2, 1, 3)
                let vs = v[(start * p)..<((start + count) * p)].reshaped([count, p, h, d]).transposed(0, 2, 1, 3)
                let o = MLXFastAttention.run(qs, ks, vs, scale: Float(1 / Double(d).squareRoot()))
                return o.transposed(0, 2, 1, 3).reshaped([count * p, c])
            }
            var start = 0
            while start < full {
                let count = Swift.min(patchesPerCall, full - start)
                let o = attend(start, count); eval(o); windows.append(o); start += count
            }
            if rem > 0 {
                let last = CoLa3DOps.attention(q[(n - p)..<n], k[(n - p)..<n], v[(n - p)..<n])
                windows.append(last[(p - rem)..<p])
            }
            out = MLX.concatenated(windows, axis: 0)
        }
        return lin(pre + "proj", out.take(level.inverses[curve], axis: 0))
    }

    func block(_ level: UtoniaLevel, stage s: Int, index i: Int, x0: MLXArray) -> MLXArray {
        let pre = "enc.enc\(s).block\(i)."
        var x = x0
        let conv = SparseOps.conv(x, w[pre + "cpe.0.weight"]!, w[pre + "cpe.0.bias"]!, level.map!)
        x = MLX.add(x, ln(pre + "cpe.2", lin(pre + "cpe.1", conv)))
        x = MLX.add(x, attention(level, block: i, stage: s, x: ln(pre + "norm1.0", x)))
        x = MLX.add(x, lin(pre + "mlp.0.fc2", CoLa3DOps.geluErf(lin(pre + "mlp.0.fc1", ln(pre + "norm2.0", x)))))
        return x
    }

    /// GridPooling (stride 2, max of the projected features, mean of the coordinates), then LayerNorm and GELU.
    func pool(_ level: UtoniaLevel, stage s: Int) -> UtoniaLevel {
        let n = level.count
        var keys = [Int64](repeating: 0, count: n)
        for i in 0..<n {
            keys[i] = Int64(level.grid[3 * i] >> 1) << 32 | Int64(level.grid[3 * i + 1] >> 1) << 16 | Int64(level.grid[3 * i + 2] >> 1)
        }
        let unique = Array(Set(keys)).sorted() // torch.unique(dim=0, sorted): lexicographic (x, y, z)
        var slot = [Int64: Int32](minimumCapacity: unique.count)
        for (j, key) in unique.enumerated() { slot[key] = Int32(j) }
        var cluster = [Int32](repeating: 0, count: n), counts = [Float](repeating: 0, count: unique.count)
        for i in 0..<n { let j = slot[keys[i]]!; cluster[i] = j; counts[Int(j)] += 1 }
        var grid = [Int32](repeating: 0, count: unique.count * 3)
        for (j, key) in unique.enumerated() {
            grid[3 * j] = Int32(key >> 32); grid[3 * j + 1] = Int32((key >> 16) & 0xFFFF); grid[3 * j + 2] = Int32(key & 0xFFFF)
        }
        let m = unique.count, c = config.channels[s], index = MLXArray(cluster)
        let projected = lin("enc.enc\(s).down.proj", level.feat)
        let pooled = MLXArray.full([m, c], values: MLXArray(-Float.infinity)).asType(.float16).at[index].maximum(projected)
        let coord = MLXArray.zeros([m, 3], dtype: .float32).at[index].add(level.coord) / MLXArray(counts).reshaped([m, 1])
        let feat = CoLa3DOps.geluErf(ln("enc.enc\(s).down.norm.0", pooled))
        var next = UtoniaLevel(grid: grid, coord: coord, feat: feat)
        next.serialize(config.orders)
        return next
    }

    /// voxels: [n*3] canonical 1024³ voxel indices of the scene mesh. Returns (features [m, 576], grid [m*3]) at stage 4,
    /// whose grid coordinates are the voxel indices divided by 16 (the 64³ latent grid).
    public func callAsFunction(voxels: [Int32], checkpoint: () throws -> Void = {}) rethrows -> (feats: MLXArray, grid: [Int32]) {
        let n = voxels.count / 3
        let (coord, feat9) = Self.directInput(voxels)
        var x = MLXArray(feat9, [n, 9]).asType(.float16)
        x = CoLa3DOps.geluErf(ln("embedding.stem.norm", lin("embedding.stem.linear", x)))
        var level = UtoniaLevel(grid: voxels, coord: MLXArray(coord, [n, 3]), feat: x)
        level.serialize(config.orders)
        for s in config.channels.indices {
            try checkpoint()
            if s > 0 { level = pool(level, stage: s) }
            var h = level.feat
            for i in 0..<config.depths[s] {
                try checkpoint()
                h = block(level, stage: s, index: i, x0: h); eval(h)
            }
            level.feat = h
        }
        return (level.feat, level.grid)
    }

    /// `align_to_slat`: Utonia features at each latent voxel (zero where the mesh left no voxel). Returns features and hit rate.
    public static func align(_ feats: MLXArray, grid: [Int32], to coords: [Int32]) -> (MLXArray, Double) {
        var slot = [Int64: Int32](minimumCapacity: grid.count / 3)
        for j in 0..<(grid.count / 3) { slot[Int64(grid[3 * j]) << 32 | Int64(grid[3 * j + 1]) << 16 | Int64(grid[3 * j + 2])] = Int32(j) }
        let sink = Int32(grid.count / 3), t = coords.count / 3
        var rows = [Int32](repeating: sink, count: t), hits = 0
        for i in 0..<t {
            if let j = slot[Int64(coords[3 * i]) << 32 | Int64(coords[3 * i + 1]) << 16 | Int64(coords[3 * i + 2])] { rows[i] = j; hits += 1 }
        }
        let padded = MLX.concatenated([feats, MLXArray.zeros([1, feats.dim(1)], dtype: feats.dtype)], axis: 0)
        return (padded.take(MLXArray(rows), axis: 0), t == 0 ? 0 : Double(hits) / Double(t))
    }
}

/// Batched SDPA over independent windows [B, H, L, D].
enum MLXFastAttention {
    static func run(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, scale: Float) -> MLXArray {
        MLXFast.scaledDotProductAttention(queries: q.asType(.float16), keys: k.asType(.float16), values: v.asType(.float16), scale: scale, mask: nil)
    }
}
