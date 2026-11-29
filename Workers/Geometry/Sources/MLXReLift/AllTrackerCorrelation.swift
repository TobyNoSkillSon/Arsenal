// SPDX-License-Identifier: MIT
// AllTracker's `CorrBlock` (nets/blocks.py): all-pairs correlation of the anchor frame's features with every target
// frame, a pyramid over the target (area halving), and a (2r+1)^2 bilinear window around each tracked position.
import Foundation
import MLX

public struct AllTrackerCorrelation {
    /// Level i: `[S * h * w, h_i * w_i]` (FP16) and its `(h_i, w_i)`.
    let pyramid: [(MLXArray, Int, Int)]
    let radius: Int
    let s: Int, h: Int, w: Int

    /// `anchor`: `[h, w, C]`, `targets`: `[S, h, w, C]`, both FP16.
    public init(anchor: MLXArray, targets: MLXArray, levels: Int, radius: Int) {
        s = targets.dim(0); h = targets.dim(1); w = targets.dim(2)
        self.radius = radius
        let c = anchor.dim(-1)
        let f1 = anchor.reshaped([1, h * w, c])
        let scale = 1 / Float(c).squareRoot()
        var f2 = targets.asType(.float32)
        var levelsOut: [(MLXArray, Int, Int)] = []
        for _ in 0..<levels {
            let hi = f2.dim(1), wi = f2.dim(2)
            let corr = matmul(f1, f2.asType(.float16).reshaped([s, hi * wi, c]).transposed(0, 2, 1)) * scale
            levelsOut.append((corr.reshaped([s * h * w, hi * wi]), hi, wi))
            f2 = Self.areaHalve(f2)
        }
        pyramid = levelsOut
    }

    /// `F.interpolate(scale_factor=0.5, mode="area")` = adaptive average pooling to `floor(size / 2)`.
    static func areaHalve(_ x: MLXArray) -> MLXArray {
        let n = x.dim(0), hi = x.dim(1), wi = x.dim(2), c = x.dim(3)
        let ho = hi / 2, wo = wi / 2
        guard ho > 0, wo > 0 else { return x[0..., ..<0, ..<0, 0...] }
        let my = poolingMatrix(output: ho, input: hi), mx = poolingMatrix(output: wo, input: wi)
        let rows = matmul(my, x.transposed(1, 0, 2, 3).reshaped([hi, n * wi * c])).reshaped([ho, n, wi, c])
        let cols = matmul(mx, rows.transposed(2, 1, 0, 3).reshaped([wi, n * ho * c])).reshaped([wo, n, ho, c])
        return cols.transposed(1, 2, 0, 3)
    }

    /// Adaptive-pool bins: output i averages inputs `floor(i * in / out) ..< ceil((i + 1) * in / out)`.
    static func poolingMatrix(output: Int, input: Int) -> MLXArray {
        MLXArray(poolingWeights(output: output, input: input), [output, input])
    }

    /// Row-major `[output, input]` averaging weights of adaptive average pooling.
    public static func poolingWeights(output: Int, input: Int) -> [Float] {
        var m = [Float](repeating: 0, count: output * input)
        for i in 0..<output {
            let start = (i * input) / output, end = ((i + 1) * input + output - 1) / output
            for j in start..<end { m[i * input + j] = 1 / Float(end - start) }
        }
        return m
    }

    /// Positions `[S, h, w, 2]` (x, y; level-0 pixels of the 1/8 grid, float32) -> `[S, h, w, levels * (2r+1)^2]`
    /// float32. Channel `a * (2r+1) + b` samples `(x + a - r, y + b - r)`, as `CorrBlock.__call__` orders them.
    public func lookup(_ coords: MLXArray) -> MLXArray {
        let n = s * h * w, k = 2 * radius + 1
        let flat = coords.reshaped([n, 2]).asType(.float32)
        let offsets = MLXArray((-radius...radius).map(Float.init))
        var out: [MLXArray] = []
        for (level, (corr, hi, wi)) in pyramid.enumerated() {
            let c = flat / Float(1 << level)
            let xq = clip(c[0..., 0].reshaped([n, 1, 1]) + offsets.reshaped([1, k, 1]), min: Float(0), max: Float(wi - 1))
            let yq = clip(c[0..., 1].reshaped([n, 1, 1]) + offsets.reshaped([1, 1, k]), min: Float(0), max: Float(hi - 1))
            let x0 = floor(xq), y0 = floor(yq)
            let wx = xq - x0, wy = yq - y0
            let xi0 = x0.asType(.int32), yi0 = y0.asType(.int32)
            let xi1 = minimum(xi0 + 1, MLXArray(Int32(wi - 1))), yi1 = minimum(yi0 + 1, MLXArray(Int32(hi - 1)))
            func gather(_ yi: MLXArray, _ xi: MLXArray) -> MLXArray {
                takeAlong(corr, (yi * Int32(wi) + xi).reshaped([n, k * k]), axis: 1).asType(.float32).reshaped([n, k, k])
            }
            let v =
                (1 - wx) * (1 - wy) * gather(yi0, xi0) + wx * (1 - wy) * gather(yi0, xi1)
                + (1 - wx) * wy * gather(yi1, xi0) + wx * wy * gather(yi1, xi1)
            out.append(v.reshaped([n, k * k]))
        }
        return concatenated(out, axis: 1).reshaped([s, h, w, pyramid.count * k * k])
    }
}
