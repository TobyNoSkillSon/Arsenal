// SPDX-License-Identifier: Apache-2.0
// Port of HairDeck (https://github.com/hyz317/HairDeck @ cb20f70, Apache-2.0): hairdeck/models/setdit.py, imgmodel.py,
// colormodel.py, spring/chaindit.py and cards/vae.py (decoder). See PORTED-FROM.md.
import Foundation
import MLX
import MLXFast
import MLXNN

// MARK: - Precision helpers

/// Matmuls run in FP16 (the release runs them in bf16 under autocast); norms, modulation and the residual stream are
/// float32, and the output heads run entirely in float32 as upstream does (`dev.amp(..., enabled=False)`).
@inline(__always) func half(_ x: MLXArray) -> MLXArray { x.dtype == .float16 ? x : x.asType(.float16) }
@inline(__always) func f32(_ x: MLXArray) -> MLXArray { x.dtype == .float32 ? x : x.asType(.float32) }

/// `Linear` evaluated with FP16 inputs, result in float32.
@inline(__always) func lin16(_ l: Linear, _ x: MLXArray) -> MLXArray { f32(l(half(x))) }

/// `Linear` with its weights upcast: the float32 output heads.
func lin32(_ l: Linear, _ x: MLXArray) -> MLXArray {
    var y = matmul(f32(x), f32(l.weight).T)
    if let b = l.bias { y += f32(b) }
    return y
}

func layerNorm(_ x: MLXArray, weight: MLXArray? = nil, bias: MLXArray? = nil, eps: Float) -> MLXArray {
    MLXFast.layerNorm(f32(x), weight: weight.map(f32), bias: bias.map(f32), eps: eps)
}

func modulate(_ x: MLXArray, shift: MLXArray, scale: MLXArray) -> MLXArray {
    x * (1 + expandedDimensions(scale, axis: 1)) + expandedDimensions(shift, axis: 1)
}

/// `timestep_embedding(t, 256)`: `[cos(1000 t f), sin(1000 t f)]`, `f = exp(-ln(1e4) i / 128)`.
public func hairDeckTimestepEmbedding(_ t: MLXArray, dim: Int = 256) -> MLXArray {
    let half = dim / 2
    let freqs = MLX.exp(-Float(log(10000.0)) * MLXArray(0..<half).asType(.float32) / Float(half))
    let args = expandedDimensions(f32(t), axis: 1) * 1000 * expandedDimensions(freqs, axis: 0)
    return concatenated([MLX.cos(args), MLX.sin(args)], axis: -1)
}

/// `nn.Sequential(Linear, SiLU, Linear)`; the checkpoint's `.0` / `.2` are mapped to `fc1` / `fc2` at load.
public final class HairDeckMLP2: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    let gelu: Bool
    init(_ input: Int, _ hidden: Int, _ output: Int, gelu: Bool = false) {
        _fc1.wrappedValue = Linear(input, hidden)
        _fc2.wrappedValue = Linear(hidden, output)
        self.gelu = gelu
    }
    func callAsFunction(_ x: MLXArray, tanhGelu: Bool = false) -> MLXArray {
        let h = lin16(fc1, x)
        let a = gelu ? (tanhGelu ? geluApproximate(h) : MLXNN.gelu(h)) : silu(h)
        return lin16(fc2, a)
    }
}

// MARK: - Set DiT (setdit.py)

final class HairDeckRMS: Module {
    @ParameterInfo(key: "w") var w: MLXArray
    init(_ d: Int) { _w.wrappedValue = MLXArray.ones([d]) }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let x = f32(x)
        return x * rsqrt(mean(x * x, axis: -1, keepDims: true) + 1e-6) * f32(w)
    }
}

final class HairDeckAttention: Module {
    let heads: Int
    @ModuleInfo(key: "q") var q: Linear
    @ModuleInfo(key: "kv") var kv: Linear
    @ModuleInfo(key: "o") var o: Linear
    @ModuleInfo(key: "qn") var qn: HairDeckRMS
    @ModuleInfo(key: "kn") var kn: HairDeckRMS
    init(dim: Int, heads: Int) {
        self.heads = heads
        _q.wrappedValue = Linear(dim, dim, bias: false)
        _kv.wrappedValue = Linear(dim, 2 * dim, bias: false)
        _o.wrappedValue = Linear(dim, dim)
        _qn.wrappedValue = HairDeckRMS(dim / heads)
        _kn.wrappedValue = HairDeckRMS(dim / heads)
    }
    func callAsFunction(_ x: MLXArray, context: MLXArray? = nil) -> MLXArray {
        let ctx = context ?? x
        let b = x.dim(0), n = x.dim(1), c = x.dim(2), m = ctx.dim(1), d = c / heads
        let qh = qn(lin16(q, x).reshaped([b, n, heads, d]).transposed(0, 2, 1, 3))
        let kvh = lin16(kv, ctx).reshaped([b, m, 2, heads, d]).transposed(2, 0, 3, 1, 4)
        let kh = kn(kvh[0]), vh = kvh[1]
        let a = MLXFast.scaledDotProductAttention(
            queries: half(qh), keys: half(kh), values: half(vh), scale: 1 / Float(d).squareRoot(), mask: .none)
        return lin16(o, a.transposed(0, 2, 1, 3).reshaped([b, n, c]))
    }
}

final class HairDeckBlock: Module {
    @ModuleInfo(key: "attn") var attn: HairDeckAttention
    @ModuleInfo(key: "xattn") var xattn: HairDeckAttention
    @ModuleInfo(key: "mlp") var mlp: HairDeckMLP2
    @ModuleInfo(key: "ada") var ada: Linear
    let dim: Int
    init(dim: Int, heads: Int) {
        self.dim = dim
        _attn.wrappedValue = HairDeckAttention(dim: dim, heads: heads)
        _xattn.wrappedValue = HairDeckAttention(dim: dim, heads: heads)
        _mlp.wrappedValue = HairDeckMLP2(dim, 4 * dim, dim, gelu: true)
        _ada.wrappedValue = Linear(dim, 9 * dim)
    }
    func callAsFunction(_ x0: MLXArray, c: MLXArray, ctx: MLXArray) -> MLXArray {
        let m = split(lin16(ada, silu(c)), parts: 9, axis: -1)
        func gate(_ g: MLXArray) -> MLXArray { expandedDimensions(g, axis: 1) }
        var x = x0
        x += gate(m[2]) * attn(modulate(layerNorm(x, eps: 1e-6), shift: m[0], scale: m[1]))
        x += gate(m[5]) * xattn(modulate(layerNorm(x, eps: 1e-6), shift: m[3], scale: m[4]), context: ctx)
        x += gate(m[8]) * mlp(modulate(layerNorm(x, eps: 1e-6), shift: m[6], scale: m[7]), tanhGelu: true)
        return x
    }
}

/// Sizes of one set DiT. `lab` sizes keep the wiring at a fraction of the cost for no-weight runs.
public struct HairDeckDiTConfig: Sendable, Equatable {
    public var tokenDim: Int, dim: Int, depth: Int, heads: Int, condDim: Int, nCtx: Int
    public static let image = HairDeckDiTConfig(tokenDim: 40, dim: 768, depth: 12, heads: 12, condDim: 1024, nCtx: 789)
    public static let chain = HairDeckDiTConfig(tokenDim: 27, dim: 384, depth: 8, heads: 6, condDim: 40, nCtx: 192)
    public static let labImage = HairDeckDiTConfig(tokenDim: 40, dim: 64, depth: 1, heads: 1, condDim: 64, nCtx: 9)
    public static let labChain = HairDeckDiTConfig(tokenDim: 27, dim: 64, depth: 1, heads: 1, condDim: 40, nCtx: 8)
}

/// The set DiT trunk with its condition encoder. `image`: ImgSetDiT (DINOv3 tokens -> `cond_proj(cond_norm(.)) +
/// ctx_pos`); `chain`: ChainDiT (card tokens -> `card_proj(card_norm(.)) + card_pos`).
public final class HairDeckSetDiT: Module {
    public enum Condition: Sendable { case image, chain }
    public let config: HairDeckDiTConfig
    let condition: Condition
    @ModuleInfo(key: "inp") var inp: Linear
    @ModuleInfo(key: "t_mlp") var tMlp: HairDeckMLP2
    @ModuleInfo(key: "pool_mlp") var poolMlp: HairDeckMLP2
    @ModuleInfo(key: "blocks") var blocks: [HairDeckBlock]
    @ModuleInfo(key: "f_ada") var fAda: Linear
    @ModuleInfo(key: "out") var out: Linear
    @ParameterInfo(key: "null_ctx") var nullCtx: MLXArray
    @ModuleInfo(key: "cond_norm") var condNorm: LayerNorm
    @ModuleInfo(key: "cond_proj") var condProj: Linear
    @ParameterInfo(key: "cond_pos") var condPos: MLXArray

    public init(_ c: HairDeckDiTConfig, condition: Condition) {
        config = c
        self.condition = condition
        _inp.wrappedValue = Linear(c.tokenDim, c.dim)
        _tMlp.wrappedValue = HairDeckMLP2(256, c.dim, c.dim)
        _poolMlp.wrappedValue = HairDeckMLP2(c.dim, c.dim, c.dim)
        _blocks.wrappedValue = (0..<c.depth).map { _ in HairDeckBlock(dim: c.dim, heads: c.heads) }
        _fAda.wrappedValue = Linear(c.dim, 2 * c.dim)
        _out.wrappedValue = Linear(c.dim, c.tokenDim)
        _nullCtx.wrappedValue = MLXArray.zeros([c.nCtx, c.dim])
        _condNorm.wrappedValue = LayerNorm(dimensions: c.condDim, eps: 1e-5)
        _condProj.wrappedValue = Linear(c.condDim, c.dim)
        _condPos.wrappedValue = MLXArray.zeros(condition == .image ? [c.nCtx, c.dim] : [1, 1, c.dim])
    }

    /// `encode_cond`: condition tokens `(B, M, condDim)` -> context `(B, M, dim)`, float32.
    public func encodeCondition(_ tokens: MLXArray) -> MLXArray {
        lin16(condProj, layerNorm(tokens, weight: condNorm.weight, bias: condNorm.bias, eps: 1e-5)) + f32(condPos)
    }

    /// The trunk up to the final norm: `(h, c)` for tokens `x (B, N, tokenDim)`, times `t (B,)`, context `(B, M, dim)`.
    func trunk(_ x: MLXArray, t: MLXArray, ctx: MLXArray) -> (MLXArray, MLXArray) {
        let c = tMlp(hairDeckTimestepEmbedding(t)) + poolMlp(mean(ctx, axis: 1))
        var h = lin16(inp, x)
        for block in blocks { h = block(h, c: c, ctx: ctx) }
        return (h, c)
    }

    /// `forward(x, t, ctx, drop)`: the velocity, float32. `drop[b]` replaces row b's context by the learned null one.
    public func callAsFunction(_ x: MLXArray, t: MLXArray, ctx: MLXArray, drop: [Bool]? = nil) -> MLXArray {
        var ctx = f32(ctx)
        if let drop {
            let mask = MLXArray(drop).reshaped([drop.count, 1, 1])
            ctx = MLX.where(mask, expandedDimensions(f32(nullCtx), axis: 0), ctx)
        }
        let (h, c) = trunk(x, t: t, ctx: ctx)
        let ss = split(lin32(fAda, silu(c)), parts: 2, axis: -1)
        return lin32(out, modulate(layerNorm(h, eps: 1e-6), shift: ss[0], scale: ss[1]))
    }

    /// Velocity with classifier-free guidance: one doubled batch, `vu + cfg (vc - vu)` (cfg 1: the conditional only).
    public func guidedVelocity(_ x: MLXArray, t: Float, ctx: MLXArray, cfg: Float) -> MLXArray {
        let b = x.dim(0)
        if cfg == 1 { return self(x, t: MLXArray([Float](repeating: t, count: b)), ctx: ctx) }
        let both = self(
            concatenated([x, x]), t: MLXArray([Float](repeating: t, count: 2 * b)), ctx: concatenated([ctx, ctx]),
            drop: [Bool](repeating: false, count: b) + [Bool](repeating: true, count: b))
        let vc = both[..<b], vu = both[b...]
        return vu + cfg * (vc - vu)
    }

    /// `fm_sample` / `euler_cfg`: Euler from `x` at t = 1 to t = 0 in `steps` uniform steps.
    public func sample(_ x0: MLXArray, ctx: MLXArray, steps: Int, cfg: Float, checkpoint: () throws -> Void = {}) throws -> MLXArray {
        var x = f32(x0)
        for i in 0..<steps {
            try checkpoint()
            let t = 1 - Float(i) / Float(steps), tn = 1 - Float(i + 1) / Float(steps)
            x += (tn - t) * guidedVelocity(x, t: t, ctx: ctx, cfg: cfg)
            eval(x)
        }
        return x
    }
}

// MARK: - Colour model (colormodel.py)

/// The image model's network with the colour head: per card 16 CIELAB colours along it.
public final class HairDeckColorDiT: Module {
    public static let bins = 16
    @ModuleInfo(key: "dit") var dit: HairDeckSetDiT
    @ModuleInfo(key: "patch") var patch: Linear
    @ModuleInfo(key: "col_ada") var colAda: Linear
    @ModuleInfo(key: "col_out") var colOut: Linear
    @ParameterInfo(key: "mu") var mu: MLXArray
    @ParameterInfo(key: "sd") var sd: MLXArray
    let patchSize: Int

    public init(_ c: HairDeckDiTConfig, patchSize: Int = 16) {
        self.patchSize = patchSize
        _dit.wrappedValue = HairDeckSetDiT(c, condition: .image)
        _patch.wrappedValue = Linear(7, c.dim)
        _colAda.wrappedValue = Linear(c.dim, 2 * c.dim)
        _colOut.wrappedValue = Linear(c.dim, Self.bins * 3)
        _mu.wrappedValue = MLXArray.zeros([3])
        _sd.wrappedValue = MLXArray.ones([3])
    }

    /// `encode_ctx`: DINOv3 tokens `(1, 5 + P, 1024)`, the crop `(S, S, 3)` in 0...255 and the matte `(S, S)` (0 / 1) ->
    /// context; per 16 px patch the mean RGB, the matte fraction and the mean RGB under the matte join the patch tokens.
    public func encodeContext(tokens: MLXArray, crop: MLXArray, matte: MLXArray) -> MLXArray {
        let ctx = dit.encodeCondition(tokens)
        let s = crop.dim(0), g = s / patchSize
        func pool(_ a: MLXArray) -> MLXArray { // (S, S, C) -> (g * g, C), mean over each patch
            let c = a.dim(2)
            return mean(a.reshaped([g, patchSize, g, patchSize, c]), axes: [1, 3]).reshaped([g * g, c])
        }
        let x = f32(crop) / 255, m = expandedDimensions(f32(matte), axis: -1)
        let frac = pool(m)
        let stats = concatenated([pool(x), frac, pool(x * m) / maximum(frac, MLXArray(Float(1e-3)))], axis: -1)
        let prefix = ctx.dim(1) - g * g
        return concatenated([ctx[0..., ..<prefix], ctx[0..., prefix...] + expandedDimensions(lin16(patch, stats), axis: 0)], axis: 1)
    }

    /// Clean, signed card tokens `(B, N, 40)` at t = 0 -> Lab `(B, N, 16, 3)`, float32.
    public func callAsFunction(_ x: MLXArray, ctx: MLXArray) -> MLXArray {
        let b = x.dim(0), n = x.dim(1)
        let (h, c) = dit.trunk(x, t: MLXArray.zeros([b]), ctx: f32(ctx))
        let ss = split(lin32(colAda, silu(c)), parts: 2, axis: -1)
        let y = lin32(colOut, modulate(layerNorm(h, eps: 1e-6), shift: ss[0], scale: ss[1])).reshaped([b, n, Self.bins, 3])
        return y * f32(sd) + f32(mu)
    }
}

// MARK: - Card VAE decoder (cards/vae.py, --dec ada)

public struct HairDeckVAEConfig: Sendable, Equatable {
    public var zdim = 32, dim = 256, depth = 4, heads = 8, length = 128, fourier = 6
    public static let released = HairDeckVAEConfig()
    public static var lab: HairDeckVAEConfig { var c = HairDeckVAEConfig(); c.dim = 32; c.depth = 1; c.heads = 2; return c }
}

final class HairDeckAdaBlock: Module {
    let heads: Int
    @ModuleInfo(key: "qkv") var qkv: Linear
    @ModuleInfo(key: "o") var o: Linear
    @ModuleInfo(key: "mlp") var mlp: HairDeckMLP2
    @ModuleInfo(key: "ada") var ada: Linear
    init(dim: Int, heads: Int) {
        self.heads = heads
        _qkv.wrappedValue = Linear(dim, 3 * dim)
        _o.wrappedValue = Linear(dim, dim)
        _mlp.wrappedValue = HairDeckMLP2(dim, 4 * dim, dim, gelu: true)
        _ada.wrappedValue = Linear(dim, 6 * dim)
    }
    /// `keep (B, L)` bool: the valid query positions of each card; padded keys are masked out.
    func callAsFunction(_ x0: MLXArray, c: MLXArray, keepMask: MLXArray) -> MLXArray {
        let m = split(expandedDimensions(lin16(ada, silu(c)), axis: 1), parts: 6, axis: -1)
        let b = x0.dim(0), n = x0.dim(1), d = x0.dim(2), hd = d / heads
        var x = x0
        let qkvh = lin16(qkv, layerNorm(x, eps: 1e-5) * (1 + m[1]) + m[0]).reshaped([b, n, 3, heads, hd]).transposed(2, 0, 3, 1, 4)
        let mask = expandedDimensions(expandedDimensions(keepMask, axis: 1), axis: 1)
        let a = MLXFast.scaledDotProductAttention(
            queries: half(qkvh[0]), keys: half(qkvh[1]), values: half(qkvh[2]), scale: 1 / Float(hd).squareRoot(), mask: .array(mask))
        x += m[2] * lin16(o, a.transposed(0, 2, 1, 3).reshaped([b, n, d]))
        return x + m[5] * mlp(layerNorm(x, eps: 1e-5) * (1 + m[4]) + m[3])
    }
}

public final class HairDeckCardDecoder: Module {
    public let config: HairDeckVAEConfig
    @ModuleInfo(key: "from_z") var fromZ: HairDeckMLP2
    @ModuleInfo(key: "q_in") var qIn: Linear
    @ModuleInfo(key: "blocks") var blocks: [HairDeckAdaBlock]
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "out") var out: Linear
    @ModuleInfo(key: "n_head") var nHead: HairDeckMLP2

    public init(_ c: HairDeckVAEConfig) {
        config = c
        _fromZ.wrappedValue = HairDeckMLP2(c.zdim, c.dim, c.dim)
        _qIn.wrappedValue = Linear(1 + 2 * c.fourier, c.dim)
        _blocks.wrappedValue = (0..<c.depth).map { _ in HairDeckAdaBlock(dim: c.dim, heads: c.heads) }
        _norm.wrappedValue = LayerNorm(dimensions: c.dim, eps: 1e-5)
        _out.wrappedValue = Linear(c.dim, 5)
        _nHead.wrappedValue = HairDeckMLP2(c.zdim, c.dim, c.length)
    }

    /// `[u, sin(2^k pi u), cos(2^k pi u)]`, k < fourier.
    func fourier(_ u: MLXArray) -> MLXArray {
        let f = MLXArray((0..<config.fourier).map { Float(pow(2.0, Double($0)) * Double.pi) })
        let a = expandedDimensions(u, axis: -1) * f
        return concatenated([expandedDimensions(u, axis: -1), MLX.sin(a), MLX.cos(a)], axis: -1)
    }

    /// Point counts of latents `z (C, zdim)`: argmax of the count head + 1, at least 3 (float32, as upstream).
    public func counts(_ z: MLXArray) -> MLXArray {
        let h = silu(lin32(nHead.fc1, z))
        return maximum(argMax(lin32(nHead.fc2, h), axis: -1) + 1, MLXArray(Int32(3)))
    }

    /// Standardised features `(C, L, 5)` of every card at `u_j = j / (n - 1)`, `j < n` (rows past n are padding).
    public func decode(_ z: MLXArray, counts n: [Int]) -> MLXArray {
        let l = config.length
        let ar = MLXArray(0..<l).asType(.float32).reshaped([1, l])
        let nn = MLXArray(n.map(Float.init)).reshaped([n.count, 1])
        let keep = ar .< nn
        let u = minimum(ar / maximum(nn - 1, MLXArray(Float(1))), MLXArray(Float(1))) * keep.asType(.float32)
        let c = fromZ(z)
        var h = lin16(qIn, fourier(u)) + expandedDimensions(c, axis: 1)
        for block in blocks { h = block(h, c: c, keepMask: keep) }
        return lin32(out, layerNorm(h, weight: norm.weight, bias: norm.bias, eps: 1e-5))
    }
}
