// SPDX-License-Identifier: MIT
// ReLift's corrector (Singer, Khriesh, Rotstein, Kasten, Litany 2026; github.com/ReLift3D/ReLift @ 98b04254,
// relift/model.py): a factorised space-time transformer over (track, 4-frame chunk) tokens; every block is attention
// along time within a track, attention across tracks within a chunk, and an MLP. Released: dim 384, depth 8, 6 heads.
import Foundation
import MLX
import MLXFast
import MLXNN

public struct ReLiftCorrectorConfig: Sendable {
    public var dim: Int, depth: Int, heads: Int, inFeats: Int, chunk: Int
    public static let released = ReLiftCorrectorConfig(dim: 384, depth: 8, heads: 6, inFeats: 14, chunk: 4)
    public static let lab = ReLiftCorrectorConfig(dim: 32, depth: 2, heads: 2, inFeats: 14, chunk: 4)
}

final class CorrectorAttention: Module {
    @ModuleInfo(key: "qkv") var qkv: Linear
    @ModuleInfo(key: "out") var out: Linear
    let heads: Int
    init(_ dim: Int, heads: Int) {
        self.heads = heads
        _qkv.wrappedValue = Linear(dim, 3 * dim)
        _out.wrappedValue = Linear(dim, dim)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let n = x.dim(0), l = x.dim(1), d = x.dim(2), dh = d / heads
        let p = qkv(x).reshaped([n, l, 3, heads, dh]).transposed(2, 0, 3, 1, 4)
        let o = MLXFast.scaledDotProductAttention(queries: p[0], keys: p[1], values: p[2], scale: 1 / Float(dh).squareRoot(), mask: nil)
        return out(o.transposed(0, 2, 1, 3).reshaped([n, l, d]))
    }
}

final class CorrectorMLP: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    init(_ input: Int, _ hidden: Int, _ output: Int) {
        _fc1.wrappedValue = Linear(input, hidden)
        _fc2.wrappedValue = Linear(hidden, output)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { fc2(gelu(fc1(x))) }
}

final class CorrectorBlock: Module {
    @ModuleInfo(key: "n1") var n1: LayerNorm
    @ModuleInfo(key: "n2") var n2: LayerNorm
    @ModuleInfo(key: "n3") var n3: LayerNorm
    @ModuleInfo(key: "time") var time: CorrectorAttention
    @ModuleInfo(key: "space") var space: CorrectorAttention
    @ModuleInfo(key: "mlp") var mlp: CorrectorMLP
    init(_ dim: Int, heads: Int) {
        _n1.wrappedValue = LayerNorm(dimensions: dim)
        _n2.wrappedValue = LayerNorm(dimensions: dim)
        _n3.wrappedValue = LayerNorm(dimensions: dim)
        _time.wrappedValue = CorrectorAttention(dim, heads: heads)
        _space.wrappedValue = CorrectorAttention(dim, heads: heads)
        _mlp.wrappedValue = CorrectorMLP(dim, 4 * dim, dim)
    }
    /// `x`: `[B, P, L, D]`.
    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let b = input.dim(0), p = input.dim(1), l = input.dim(2), d = input.dim(3)
        var x = input + time(n1(input).reshaped([b * p, l, d])).reshaped([b, p, l, d])
        let y = n2(x).transposed(0, 2, 1, 3).reshaped([b * l, p, d])
        // swiftlint:disable:next shorthand_operator
        x = x + space(y).reshaped([b, l, p, d]).transposed(0, 2, 1, 3)
        return x + mlp(n3(x))
    }
}

public final class ReLiftCorrector: Module {
    public let config: ReLiftCorrectorConfig
    @ModuleInfo(key: "embed") var embed: Linear
    @ModuleInfo(key: "point") var point: CorrectorMLP
    @ModuleInfo(key: "blocks") var blocks: [CorrectorBlock]
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "head") var head: Linear

    public init(_ c: ReLiftCorrectorConfig = .released) {
        config = c
        _embed.wrappedValue = Linear(c.chunk * c.inFeats, c.dim)
        _point.wrappedValue = CorrectorMLP(3 * 32, c.dim, c.dim)
        _blocks.wrappedValue = (0..<c.depth).map { _ in CorrectorBlock(c.dim, heads: c.heads) }
        _norm.wrappedValue = LayerNorm(dimensions: c.dim)
        _head.wrappedValue = Linear(c.dim, c.chunk * 3)
    }

    /// `sinusoid`: `x (...)` -> `(..., dim)` of `[sin(x w_k), cos(x w_k)]`, `w_k = max_period^(-k / (dim/2))`, float32.
    static func sinusoid(_ x: MLXArray, dim: Int, maxPeriod: Double = 10000) -> MLXArray {
        let half = dim / 2
        let f = MLXArray((0..<half).map { Float(exp(-log(maxPeriod) * Double($0) / Double(half))) })
        let a = expandedDimensions(x.asType(.float32), axis: -1) * f
        return concatenated([sin(a), cos(a)], axis: -1)
    }

    /// Token embedding before the first block: `[B, P, L, D]`.
    public func tokens(_ feats: MLXArray, anchor: MLXArray) -> MLXArray {
        let b = feats.dim(0), t = feats.dim(1), p = feats.dim(2), k = config.chunk, l = t / k
        let dtype = DType.float16
        var x = embed(feats.asType(dtype).transposed(0, 2, 1, 3).reshaped([b, p, l, k * config.inFeats]))
        // swiftlint:disable:next shorthand_operator
        x = x + Self.sinusoid(MLXArray(0..<l), dim: config.dim, maxPeriod: 1000).asType(dtype)
        let pos = Self.sinusoid(anchor * 8, dim: 32).reshaped([b, p, 96]).asType(dtype)
        return x + expandedDimensions(point(pos), axis: 2)
    }

    /// `feats`: `[B, T, P, 14]`, `anchor`: `[B, P, 3]` (float32) -> the scaled correction `[B, T, P, 3]` (float32).
    /// T must be a multiple of the chunk.
    public func callAsFunction(_ feats: MLXArray, anchor: MLXArray) -> MLXArray {
        let b = feats.dim(0), t = feats.dim(1), p = feats.dim(2)
        precondition(t % config.chunk == 0 && feats.dim(3) == config.inFeats)
        var x = tokens(feats, anchor: anchor)
        for block in blocks { x = block(x) }
        let v = head(norm(x)).asType(.float32).reshaped([b, p, t, 3])
        return v.transposed(0, 2, 1, 3)
    }
}
