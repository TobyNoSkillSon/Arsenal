// SPDX-License-Identifier: Apache-2.0
// Resampling as Solv3R's PyTorch code does it, written as separable weight matrices (see PORTED-FROM.md).
import Foundation
import MLX

public enum Solv3RResample {
    public enum Filter { case bilinear, bicubic }

    /// PyTorch's antialiased interpolation weights (`F.interpolate(..., antialias=True, align_corners=False)`,
    /// aten `_compute_indices_min_size_weights_aa`): row-major `(output, input)`. Downscaling widens the filter by
    /// the scale; bicubic uses Keys' a = -0.5 in this path, bilinear the triangle filter.
    public static func weights(input: Int, output: Int, filter: Filter) -> [Float] {
        let scale = Double(input) / Double(output)
        let interp = filter == .bicubic ? 2.0 : 1.0
        let support = scale >= 1 ? interp * scale : interp
        let invscale = scale >= 1 ? 1 / scale : 1
        func kernel(_ t: Double) -> Double {
            let x = abs(t)
            switch filter {
            case .bilinear: return x < 1 ? 1 - x : 0
            case .bicubic:
                let a = -0.5
                if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
                if x < 2 { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a }
                return 0
            }
        }
        var result = [Float](repeating: 0, count: output * input)
        for i in 0..<output {
            let center = scale * (Double(i) + 0.5)
            let xmin = max(Int(center - support + 0.5), 0)
            let xmax = min(Int(center + support + 0.5), input)
            var row = [Double](), total = 0.0
            for j in xmin..<max(xmin, xmax) {
                let w = kernel((Double(j) - center + 0.5) * invscale)
                row.append(w); total += w
            }
            for (k, w) in row.enumerated() { result[i * input + xmin + k] = Float(total != 0 ? w / total : 0) }
        }
        return result
    }

    /// Plain bilinear weights (`F.interpolate(mode="bilinear", align_corners=False)` without antialiasing): `(output, input)`.
    public static func bilinearWeights(input: Int, output: Int) -> [Float] {
        let scale = Double(input) / Double(output)
        var result = [Float](repeating: 0, count: output * input)
        for i in 0..<output {
            let source = max((Double(i) + 0.5) * scale - 0.5, 0)
            let i0 = min(Int(source), input - 1), i1 = min(i0 + 1, input - 1)
            let l1 = source - Double(i0), l0 = 1 - l1
            result[i * input + i0] += Float(l0)
            result[i * input + i1] += Float(l1)
        }
        return result
    }

    /// Applies `(outH, H)` and `(outW, W)` weights to `(B, H, W, C)`.
    static func separable(_ x: MLXArray, rows: MLXArray, cols: MLXArray) -> MLXArray {
        let b = x.dim(0), h = x.dim(1), w = x.dim(2), c = x.dim(3), oh = rows.dim(0), ow = cols.dim(0)
        // rows: (oh, h) @ (b, h, w*c)
        var y = matmul(rows, x.reshaped([b, h, w * c])).reshaped([b, oh, w, c])
        // cols: (ow, w) @ (b*oh, w, c)
        y = matmul(cols, y.reshaped([b * oh, w, c])).reshaped([b, oh, ow, c])
        return y
    }

    /// Bilinear resize of `(B, h, w, C)` to `height x width`, float32, as `F.interpolate(mode="bilinear")`.
    public static func bilinear(_ x: MLXArray, height: Int, width: Int) -> MLXArray {
        let rows = MLXArray(bilinearWeights(input: x.dim(1), output: height), [height, x.dim(1)])
        let cols = MLXArray(bilinearWeights(input: x.dim(2), output: width), [width, x.dim(2)])
        return separable(x.asType(.float32), rows: rows, cols: cols)
    }

    /// Antialiased bilinear resize of an `(H, W, 3)` image in [0, 1] to `height x width`, clamped to [0, 1]
    /// (solv3r/images.py `resize`).
    public static func resizeImage(_ image: MLXArray, height: Int, width: Int) -> MLXArray {
        let h = image.dim(0), w = image.dim(1)
        if h == height && w == width { return image.asType(.float32) }
        let rows = MLXArray(weights(input: h, output: height, filter: .bilinear), [height, h])
        let cols = MLXArray(weights(input: w, output: width, filter: .bilinear), [width, w])
        return clip(separable(image.asType(.float32).expandedDimensions(axis: 0), rows: rows, cols: cols)[0], min: 0, max: 1)
    }

    /// Model size of an image: the long side to 504, each side rounded (half to even, as Python) to a multiple of 14.
    public static func modelSize(height: Int, width: Int, longSide: Int = 504, patch: Int = 14) -> (height: Int, width: Int) {
        let s = Double(longSide) / Double(max(height, width))
        func side(_ v: Int) -> Int { max(patch, Int((Double(v) * s / Double(patch)).rounded(.toNearestOrEven)) * patch) }
        return (side(height), side(width))
    }
    /// MoGe's normalized view-plane UV grid `(height, width, 2)`, row-major (u, v) pairs.
    public static func uvValues(height: Int, width: Int, aspect: Float) -> [Float] {
        let sx = Double(aspect) / (1 + Double(aspect * aspect)).squareRoot()
        let sy = 1 / (1 + Double(aspect * aspect)).squareRoot()
        func linspace(_ span: Double, _ n: Int) -> [Double] {
            let lo = -span * Double(n - 1) / Double(n), hi = span * Double(n - 1) / Double(n)
            return n == 1 ? [lo] : (0..<n).map { lo + (hi - lo) * Double($0) / Double(n - 1) }
        }
        let u = linspace(sx, width), v = linspace(sy, height)
        var values = [Float](); values.reserveCapacity(height * width * 2)
        for y in 0..<height { for x in 0..<width { values.append(Float(u[x])); values.append(Float(v[y])) } }
        return values
    }

    public static func uvGrid(height: Int, width: Int, aspect: Float) -> MLXArray {
        MLXArray(uvValues(height: height, width: width, aspect: aspect), [height, width, 2])
    }

    /// Concatenates the UV grid to `(B, H, W, C)` as two trailing channels.
    static func concatUV(_ x: MLXArray, aspect: Float) -> MLXArray {
        let uv = uvGrid(height: x.dim(1), width: x.dim(2), aspect: aspect).asType(x.dtype)
        return concatenated([x, broadcast(uv.expandedDimensions(axis: 0), to: [x.dim(0), x.dim(1), x.dim(2), 2])], axis: -1)
    }
}
