// SPDX-License-Identifier: Apache-2.0. MLX-Swift port of kopperx/RelayVSR @ e8567733 (see PORTED-FROM.md).
// Shared operations: windowed attention by tile gathering, resize matrices and RoPE tables.
import Foundation
import MLX
import MLXFast
import MLXNN

/// A rectangular spatial window over a token grid, as the maker's two attention kinds define it.
public struct SpatialWindow: Hashable, Sendable {
    /// `clamped`: Wan's window of min(window, grid) tokens, top-left = clamp(q − w//2, 0, grid − w) (shifted inward
    /// at the borders). `centred`: Flash's half-open, query-centred window dy ∈ [−h/2, h/2), truncated at the borders.
    public enum Mode: Hashable, Sendable { case clamped, centred }
    public let height: Int, width: Int, mode: Mode
    public init(_ height: Int, _ width: Int, _ mode: Mode) { self.height = height; self.width = width; self.mode = mode }

    /// Visible key rows for query row `q` on an axis of `n` tokens, as a half-open range.
    func range(_ q: Int, size: Int, n: Int) -> Range<Int> {
        switch mode {
        case .clamped:
            let w = min(size, n), top = min(max(q - w / 2, 0), n - w)
            return top..<(top + w)
        case .centred:
            return max(0, q - size / 2)..<min(n, q + size / 2)
        }
    }
}

/// The host-side layout of a `WindowPlan`: gather indices and the boolean mask as Swift arrays (checked without a GPU).
public struct WindowLayout {
    public let tiles: Int, tileTokens: Int, tileH: Int, tileW: Int
    public let queryIndex: [Int32] // [tiles · tileTokens], clamped into the grid
    public let valid: [Bool] // [tiles · tileTokens]: the query lies inside the grid
    public let inverse: [Int32] // [H · W]: token → position in the tiled query order
    public let keyIndex: [[Int32]] // per plane [tiles · regionTokens]
    public let regionTokens: [Int]
    public let mask: [Bool] // [tiles · tileTokens · Σ regionTokens]

    public init(height: Int, width: Int, planes: [SpatialWindow], tile: (Int, Int) = (16, 16)) {
        tileH = min(tile.0, height); tileW = min(tile.1, width)
        let ty = (height + tileH - 1) / tileH, tx = (width + tileW - 1) / tileW
        tiles = ty * tx; tileTokens = tileH * tileW
        var qIdx = [Int32](repeating: 0, count: tiles * tileTokens), inv = [Int32](repeating: 0, count: height * width)
        var valid = [Bool](repeating: false, count: tiles * tileTokens)
        for t in 0..<tiles {
            let y0 = (t / tx) * tileH, x0 = (t % tx) * tileW
            for i in 0..<tileTokens {
                let y = y0 + i / tileW, x = x0 + i % tileW
                let inside = y < height && x < width
                qIdx[t * tileTokens + i] = Int32(min(y, height - 1) * width + min(x, width - 1))
                valid[t * tileTokens + i] = inside
                if inside { inv[y * width + x] = Int32(t * tileTokens + i) }
            }
        }
        // Region per plane and axis: the union of a tile's windows, fixed to the largest size so all tiles share a shape.
        var regions: [Int] = [], starts: [(ry: Int, rx: Int, sy: (Int) -> Int, sx: (Int) -> Int)] = []
        for plane in planes {
            func axis(_ n: Int, _ tile: Int, _ size: Int) -> (len: Int, start: (Int) -> Int) {
                var len = 0
                for t0 in stride(from: 0, to: n, by: tile) {
                    let lo = plane.range(t0, size: size, n: n).lowerBound, hi = plane.range(min(t0 + tile, n) - 1, size: size, n: n).upperBound
                    len = max(len, hi - lo)
                }
                return (len, { t0 in min(plane.range(t0, size: size, n: n).lowerBound, n - len) })
            }
            let ay = axis(height, tileH, plane.height), ax = axis(width, tileW, plane.width)
            regions.append(ay.len * ax.len); starts.append((ay.len, ax.len, ay.start, ax.start))
        }
        let total = regions.reduce(0, +)
        var kIdx: [[Int32]] = [], m = [Bool](repeating: false, count: tiles * tileTokens * total)
        var offset = 0
        for (p, plane) in planes.enumerated() {
            let (_, rx, startY, startX) = starts[p], r = regions[p]
            var idx = [Int32](repeating: 0, count: tiles * r)
            for t in 0..<tiles {
                let y0 = (t / tx) * tileH, x0 = (t % tx) * tileW, sy = startY(y0), sx = startX(x0)
                for j in 0..<r { idx[t * r + j] = Int32((sy + j / rx) * width + sx + j % rx) }
                for i in 0..<tileTokens where valid[t * tileTokens + i] {
                    let y = y0 + i / tileW, x = x0 + i % tileW, base = (t * tileTokens + i) * total + offset
                    let rows = plane.range(y, size: plane.height, n: height), cols = plane.range(x, size: plane.width, n: width)
                    for ky in rows { for kx in cols { m[base + (ky - sy) * rx + kx - sx] = true } }
                }
            }
            kIdx.append(idx); offset += r
        }
        // Padded queries (outside the grid) see their first key so their softmax stays finite; they are discarded.
        for q in 0..<(tiles * tileTokens) where !valid[q] { m[q * total] = true }
        queryIndex = qIdx; self.valid = valid; inverse = inv; keyIndex = kIdx; regionTokens = regions; mask = m
    }
}

/// Windowed attention on an H×W grid as dense attention per query tile: each tile of th×tw queries attends to a fixed
/// rectangle per key plane covering every window in the tile; the mask keeps exactly each query's own window.
public final class WindowPlan {
    public let height: Int, width: Int, tiles: Int, tileTokens: Int
    public let planes: [SpatialWindow]
    let queryIndex: MLXArray, inverse: MLXArray, keyIndex: [MLXArray]
    public let regionTokens: [Int]
    public let mask: MLXArray // [tiles, 1, tileTokens, Σ regionTokens] bool

    public init(height: Int, width: Int, planes: [SpatialWindow], tile: (Int, Int) = (16, 16)) {
        self.height = height; self.width = width; self.planes = planes
        let l = WindowLayout(height: height, width: width, planes: planes, tile: tile)
        tiles = l.tiles; tileTokens = l.tileTokens; regionTokens = l.regionTokens
        queryIndex = MLXArray(l.queryIndex); inverse = MLXArray(l.inverse); keyIndex = l.keyIndex.map { MLXArray($0) }
        mask = MLXArray(l.mask, [tiles, 1, tileTokens, l.regionTokens.reduce(0, +)])
    }

    /// q [1, Hq, H·W, D]; planes of k, v [1, Hkv, H·W, D] in plane order → [1, Hq, H·W, D].
    public func attend(_ q: MLXArray, keys: [MLXArray], values: [MLXArray], scale: Float) -> MLXArray {
        precondition(keys.count == planes.count && values.count == planes.count && q.dim(0) == 1)
        let (hq, d) = (q.dim(1), q.dim(3))
        let qt = q.take(queryIndex, axis: 2).reshaped([hq, tiles, tileTokens, d]).transposed(1, 0, 2, 3)
        func gather(_ xs: [MLXArray]) -> MLXArray {
            concatenated(
                zip(xs, zip(keyIndex, regionTokens)).map { x, ir in
                    x.take(ir.0, axis: 2).reshaped([x.dim(1), tiles, ir.1, d]).transposed(1, 0, 2, 3)
                }, axis: 2)
        }
        let out = MLXFast.scaledDotProductAttention(queries: qt, keys: gather(keys), values: gather(values), scale: scale, mask: mask)
        return out.transposed(1, 0, 2, 3).reshaped([1, hq, tiles * tileTokens, d]).take(inverse, axis: 2)
    }
}

public enum RelayVSRResize {
    /// PyTorch `F.interpolate(mode="bilinear", align_corners=False)` for an integer scale on one axis: (out, in).
    public static func bilinear(inN: Int, scale: Int) -> MLXArray { MLXArray(bilinearWeights(inN: inN, scale: scale), [inN * scale, inN]) }
    public static func bilinearWeights(inN: Int, scale: Int) -> [Float] {
        let outN = inN * scale
        var m = [Float](repeating: 0, count: outN * inN)
        for o in 0..<outN {
            let src = max(0, (Double(o) + 0.5) / Double(scale) - 0.5)
            let i0 = min(Int(src.rounded(.down)), inN - 1), i1 = min(i0 + 1, inN - 1), l = src - Double(i0)
            m[o * inN + i0] += Float(1 - l); m[o * inN + i1] += Float(l)
        }
        return m
    }

    /// PyTorch `F.interpolate(mode="bicubic", align_corners=False)` (A = −0.75, edge taps replicated): (out, in).
    public static func bicubic(inN: Int, scale: Int) -> MLXArray { MLXArray(bicubicWeights(inN: inN, scale: scale), [inN * scale, inN]) }
    public static func bicubicWeights(inN: Int, scale: Int) -> [Float] {
        let outN = inN * scale, a = -0.75
        func w(_ x: Double) -> Double {
            let x = abs(x)
            if x <= 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
            if x < 2 { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a }
            return 0
        }
        var m = [Float](repeating: 0, count: outN * inN)
        for o in 0..<outN {
            let src = (Double(o) + 0.5) / Double(scale) - 0.5, f = src.rounded(.down), t = src - f
            for k in -1...2 { m[o * inN + min(max(Int(f) + k, 0), inN - 1)] += Float(w(Double(k) - t)) }
        }
        return m
    }

    /// Separable resize of channels-last (H, W, C) with per-axis matrices; fp32 accumulation, result in `x.dtype`.
    public static func apply(_ x: MLXArray, y my: MLXArray, x mx: MLXArray) -> MLXArray {
        let f = x.asType(.float32).transposed(2, 0, 1) // (C, H, W)
        let out = matmul(my, matmul(f, mx.transposed()))
        return out.transposed(1, 2, 0).asType(x.dtype)
    }
}

/// Interleaved-pair rotary tables (cos, sin) with one value per pair, angles built in Double.
enum Rope {
    /// Per-axis inverse frequencies 1/θ^(2j/dim), j < dim/2.
    static func inverse(_ dim: Int, theta: Double = 10000) -> [Double] { (0..<(dim / 2)).map { 1 / pow(theta, Double(2 * $0) / Double(dim)) } }

    /// Tables for tokens at (t, y, x) positions, axes concatenated in order: [N, pairs] each.
    static func tables(positions: [(Int, Int, Int)], dims: (Int, Int, Int), dtype: DType = .float32) -> (MLXArray, MLXArray) {
        let inv = [inverse(dims.0), inverse(dims.1), inverse(dims.2)], pairs = (dims.0 + dims.1 + dims.2) / 2
        var c = [Float](), s = [Float]()
        c.reserveCapacity(positions.count * pairs); s.reserveCapacity(positions.count * pairs)
        for (t, y, x) in positions {
            for (axis, p) in [t, y, x].enumerated() { for f in inv[axis] { c.append(Float(cos(Double(p) * f))); s.append(Float(sin(Double(p) * f))) } }
        }
        return (MLXArray(c, [positions.count, pairs]).asType(dtype), MLXArray(s, [positions.count, pairs]).asType(dtype))
    }

    static func grid(t: Int, height: Int, width: Int) -> [(Int, Int, Int)] {
        var p: [(Int, Int, Int)] = []
        p.reserveCapacity(height * width)
        for y in 0..<height { for x in 0..<width { p.append((t, y, x)) } }
        return p
    }

    /// x [..., N, D] with (even, odd) pairs; cos/sin [N, D/2] broadcast over leading axes. Computed in cos's dtype.
    static func apply(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let shape = x.shape
        let p = x.asType(cos.dtype).reshaped(Array(shape.dropLast()) + [shape.last! / 2, 2])
        let even = p[.ellipsis, 0], odd = p[.ellipsis, 1]
        return stacked([even * cos - odd * sin, even * sin + odd * cos], axis: -1).reshaped(shape).asType(x.dtype)
    }
}

/// RMS normalisation over the last axis with a weight (PyTorch `nn.RMSNorm` / the maker's RMSNorm2d: fp32 inside).
final class RMSNormLayer: Module, UnaryLayer {
    let weight: MLXArray
    let eps: Float
    init(_ dim: Int, eps: Float) { weight = MLXArray.ones([dim]); self.eps = eps }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let f = x.asType(.float32)
        return (f * rsqrt((f * f).mean(axis: -1, keepDims: true) + eps) * weight.asType(.float32)).asType(x.dtype)
    }
}

/// LayerNorm without affine in fp32 (diffusers `FP32LayerNorm(elementwise_affine=False)`), returned in fp32.
func layerNorm32(_ x: MLXArray, eps: Float, weight: MLXArray? = nil, bias: MLXArray? = nil) -> MLXArray {
    MLXFast.layerNorm(x.asType(.float32), weight: weight?.asType(.float32), bias: bias?.asType(.float32), eps: eps)
}
