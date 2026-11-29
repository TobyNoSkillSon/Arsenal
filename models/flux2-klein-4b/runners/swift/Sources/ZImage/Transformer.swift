// SPDX-License-Identifier: MIT
// The Z-Image single-stream DiT (diffusers ZImageTransformer2DModel, mflux ZImageTransformer): image tokens run two
// time-modulated noise-refiner blocks, caption features two unmodulated context-refiner blocks, then 30 modulated
// blocks over [image, caption]; a modulated LayerNorm head maps image tokens back to 2 × 2 × 16 patches. 3-axis RoPE
// (caption position, row, column) rotates adjacent pairs. Parameter names follow the module tree below; Weights.swift
// maps the diffusers checkpoint onto it. Activations run in the weights' dtype (BF16); RoPE rotates in float32 against
// float32 tables and returns to BF16, as diffusers and mflux do; RMSNorm is the fused kernel (float32 accumulation).
import Foundation
import MLX
import MLXFast
import MLXNN

/// A low-rank adapter on one Linear: y = W·x + scale · B·(A·x). Kept outside the parameter tree (a plain class), so the
/// strict checkpoint load sees only the base weights; `scale` 0 skips the branch.
public final class ZImageLoRA {
    public let a: MLXArray, b: MLXArray // A [r, in], B [out, r]
    public var scale: Float = 0
    public init(a: MLXArray, b: MLXArray) { self.a = a; self.b = b }
}

/// Linear with an optional adapter (PEFT's `base(x) + lora_B(lora_A(x)) · scaling`).
public final class ZLinear: Linear {
    public var lora: ZImageLoRA?
    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = super.callAsFunction(x)
        guard let lora, lora.scale != 0 else { return y }
        let delta = matmul(matmul(x, lora.a.transposed()), lora.b.transposed())
        return y + (MLXArray(lora.scale).asType(delta.dtype) * delta).asType(y.dtype)
    }
}

/// Adjacent-pair rotation in float32: x [B, L, H, D], cos/sin [L, D/2] float32; returns x's dtype.
func zImageRope(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
    let s = x.shape
    let pairs = x.reshaped(s[0], s[1], s[2], s[3] / 2, 2).asType(.float32)
    let c = cos[.newAxis, 0..., .newAxis, 0...], n = sin[.newAxis, 0..., .newAxis, 0...]
    let x0 = pairs[.ellipsis, 0], x1 = pairs[.ellipsis, 1]
    return stacked([x0 * c - x1 * n, x0 * n + x1 * c], axis: -1).reshaped(s).asType(x.dtype)
}

public final class ZImageAttention: Module {
    let heads: Int, headDim: Int
    @ModuleInfo(key: "to_q") var toQ: ZLinear
    @ModuleInfo(key: "to_k") var toK: ZLinear
    @ModuleInfo(key: "to_v") var toV: ZLinear
    @ModuleInfo(key: "to_out") var toOut: ZLinear
    @ModuleInfo(key: "norm_q") var normQ: RMSNorm
    @ModuleInfo(key: "norm_k") var normK: RMSNorm
    init(_ c: ZImageTransformerConfig) {
        heads = c.heads; headDim = c.headDim
        _toQ.wrappedValue = ZLinear(c.dim, c.dim, bias: false); _toK.wrappedValue = ZLinear(c.dim, c.dim, bias: false)
        _toV.wrappedValue = ZLinear(c.dim, c.dim, bias: false); _toOut.wrappedValue = ZLinear(c.dim, c.dim, bias: false)
        _normQ.wrappedValue = RMSNorm(dimensions: headDim, eps: 1e-5); _normK.wrappedValue = RMSNorm(dimensions: headDim, eps: 1e-5)
    }
    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        let q = zImageRope(normQ(toQ(x).reshaped(b, l, heads, headDim)), cos: cos, sin: sin).transposed(0, 2, 1, 3)
        let k = zImageRope(normK(toK(x).reshaped(b, l, heads, headDim)), cos: cos, sin: sin).transposed(0, 2, 1, 3)
        let v = toV(x).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(headDim).squareRoot(), mask: .none)
        return toOut(out.transposed(0, 2, 1, 3).reshaped(b, l, heads * headDim))
    }
}

public final class ZImageFeedForward: Module {
    @ModuleInfo var w1: ZLinear
    @ModuleInfo var w2: ZLinear
    @ModuleInfo var w3: ZLinear
    init(_ c: ZImageTransformerConfig) {
        _w1.wrappedValue = ZLinear(c.dim, c.hidden, bias: false)
        _w2.wrappedValue = ZLinear(c.hidden, c.dim, bias: false)
        _w3.wrappedValue = ZLinear(c.dim, c.hidden, bias: false)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { w2(silu(w1(x)) * w3(x)) }
}

/// One block; `modulated` blocks (noise refiner, main layers) take adaLN scale/gate from the time embedding.
public final class ZImageBlock: Module {
    let modulated: Bool
    @ModuleInfo var attention: ZImageAttention
    @ModuleInfo(key: "feed_forward") var feedForward: ZImageFeedForward
    @ModuleInfo(key: "attention_norm1") var attentionNorm1: RMSNorm
    @ModuleInfo(key: "attention_norm2") var attentionNorm2: RMSNorm
    @ModuleInfo(key: "ffn_norm1") var ffnNorm1: RMSNorm
    @ModuleInfo(key: "ffn_norm2") var ffnNorm2: RMSNorm
    @ModuleInfo(key: "adaLN_modulation") var modulation: ZLinear?
    init(_ c: ZImageTransformerConfig, modulated: Bool) {
        self.modulated = modulated
        _attention.wrappedValue = ZImageAttention(c); _feedForward.wrappedValue = ZImageFeedForward(c)
        _attentionNorm1.wrappedValue = RMSNorm(dimensions: c.dim, eps: c.normEps); _attentionNorm2.wrappedValue = RMSNorm(dimensions: c.dim, eps: c.normEps)
        _ffnNorm1.wrappedValue = RMSNorm(dimensions: c.dim, eps: c.normEps); _ffnNorm2.wrappedValue = RMSNorm(dimensions: c.dim, eps: c.normEps)
        _modulation.wrappedValue = modulated ? ZLinear(c.adaLN, 4 * c.dim, bias: true) : nil
    }
    /// x [1, L, dim]; t [1, adaLN] (unused by context blocks).
    public func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray, t: MLXArray?) -> MLXArray {
        guard let modulation, let t else {
            let h = x + attentionNorm2(attention(attentionNorm1(x), cos: cos, sin: sin))
            return h + ffnNorm2(feedForward(ffnNorm1(h)))
        }
        let parts = MLX.split(modulation(t)[0..., .newAxis, 0...], parts: 4, axis: -1)
        let scaleMSA = 1 + parts[0], gateMSA = MLX.tanh(parts[1]), scaleMLP = 1 + parts[2], gateMLP = MLX.tanh(parts[3])
        let h = x + gateMSA * attentionNorm2(attention(attentionNorm1(x) * scaleMSA, cos: cos, sin: sin))
        return h + gateMLP * ffnNorm2(feedForward(ffnNorm1(h) * scaleMLP))
    }
}

public final class ZImageTimestepEmbedder: Module {
    @ModuleInfo var linear1: Linear
    @ModuleInfo var linear2: Linear
    init(_ c: ZImageTransformerConfig) {
        _linear1.wrappedValue = Linear(256, c.timestepMid, bias: true); _linear2.wrappedValue = Linear(c.timestepMid, c.adaLN, bias: true)
    }
    /// [cos | sin] of t · exp(−ln(10⁴) · i / 128) in float32 (t already scaled by 1000), cast to the weights' dtype as
    /// diffusers does before its MLP.
    public static func sinusoid(_ t: MLXArray) -> MLXArray {
        let half = 128
        let freqs = MLX.exp(Float(-Foundation.log(10000.0)) * MLXArray(0..<half).asType(.float32) / Float(half))
        let args = t.asType(.float32)[0..., .newAxis] * freqs[.newAxis, 0...]
        return concatenated([MLX.cos(args), MLX.sin(args)], axis: -1)
    }
    public func callAsFunction(_ t: MLXArray) -> MLXArray {
        linear2(silu(linear1(Self.sinusoid(t).asType(linear1.weight.dtype))))
    }
}

public final class ZImageFinalLayer: Module {
    @ModuleInfo var norm: LayerNorm
    @ModuleInfo var linear: Linear
    @ModuleInfo(key: "adaLN_modulation") var modulation: Linear
    init(_ c: ZImageTransformerConfig) {
        _norm.wrappedValue = LayerNorm(dimensions: c.dim, eps: 1e-6, affine: false)
        _linear.wrappedValue = Linear(c.dim, c.patchFeatures, bias: true)
        _modulation.wrappedValue = Linear(c.adaLN, c.dim, bias: true)
    }
    func callAsFunction(_ x: MLXArray, t: MLXArray) -> MLXArray {
        linear(norm(x) * (1 + modulation(silu(t)))[0..., .newAxis, 0...])
    }
}

/// RoPE tables for one image size and caption length, built once per request on the host.
public struct ZImageRopeTables {
    public let image: (cos: MLXArray, sin: MLXArray), caption: (cos: MLXArray, sin: MLXArray), unified: (cos: MLXArray, sin: MLXArray)
    public init(gridH: Int, gridW: Int, captionLength: Int, config: ZImageTransformerConfig) {
        let capPadded = ZImagePositions.padded(captionLength)
        let imageIDs = ZImagePositions.imageIDs(gridH: gridH, gridW: gridW, captionPadded: capPadded)
        let capIDs = ZImagePositions.captionIDs(captionLength)
        let half = config.headDim / 2
        func table(_ ids: [[Int]]) -> (cos: MLXArray, sin: MLXArray) {
            let t = ZImageRope.tables(ids, axes: config.axes, theta: config.ropeTheta)
            return (MLXArray(t.cos, [ids.count, half]), MLXArray(t.sin, [ids.count, half]))
        }
        image = table(imageIDs); caption = table(capIDs)
        unified = (concatenated([image.cos, caption.cos], axis: 0), concatenated([image.sin, caption.sin], axis: 0))
    }
}

public final class ZImageTransformer: Module {
    public let config: ZImageTransformerConfig
    @ModuleInfo(key: "x_embedder") var xEmbedder: Linear
    @ModuleInfo(key: "final_layer") var finalLayer: ZImageFinalLayer
    @ModuleInfo(key: "t_embedder") var tEmbedder: ZImageTimestepEmbedder
    @ModuleInfo(key: "cap_norm") var capNorm: RMSNorm
    @ModuleInfo(key: "cap_linear") var capLinear: Linear
    @ParameterInfo(key: "x_pad_token") var xPadToken: MLXArray
    @ParameterInfo(key: "cap_pad_token") var capPadToken: MLXArray
    @ModuleInfo(key: "noise_refiner") public var noiseRefiner: [ZImageBlock]
    @ModuleInfo(key: "context_refiner") public var contextRefiner: [ZImageBlock]
    @ModuleInfo public var layers: [ZImageBlock]

    public init(_ c: ZImageTransformerConfig) {
        config = c
        _xEmbedder.wrappedValue = Linear(c.patchFeatures, c.dim, bias: true)
        _finalLayer.wrappedValue = ZImageFinalLayer(c)
        _tEmbedder.wrappedValue = ZImageTimestepEmbedder(c)
        _capNorm.wrappedValue = RMSNorm(dimensions: c.capFeatures, eps: c.normEps)
        _capLinear.wrappedValue = Linear(c.capFeatures, c.dim, bias: true)
        _xPadToken.wrappedValue = MLXArray.zeros([1, c.dim]); _capPadToken.wrappedValue = MLXArray.zeros([1, c.dim])
        _noiseRefiner.wrappedValue = (0..<c.refinerLayers).map { _ in ZImageBlock(c, modulated: true) }
        _contextRefiner.wrappedValue = (0..<c.refinerLayers).map { _ in ZImageBlock(c, modulated: false) }
        _layers.wrappedValue = (0..<c.layers).map { _ in ZImageBlock(c, modulated: true) }
    }

    /// Every adapted Linear, by checkpoint-relative module path (for attaching and scaling a LoRA).
    public func adaptable() -> [String: ZLinear] {
        var out: [String: ZLinear] = [:]
        for (path, module) in leafModules().flattened() { if let linear = module as? ZLinear { out[path] = linear } }
        return out
    }

    /// Latents [16, H/8, W/8] → image tokens [(H/16)·(W/16), 64]: token (row, column), feature (dy·2 + dx)·16 + c.
    public static func patchify(_ latents: MLXArray) -> MLXArray {
        let (c, h, w) = (latents.dim(0), latents.dim(1), latents.dim(2))
        return latents.reshaped(c, h / 2, 2, w / 2, 2).transposed(1, 3, 2, 4, 0).reshaped((h / 2) * (w / 2), 4 * c)
    }

    /// Image tokens [(H/16)·(W/16), 64] → [16, H/8, W/8] (the inverse of `patchify`).
    public static func unpatchify(_ tokens: MLXArray, gridH: Int, gridW: Int, channels: Int = 16) -> MLXArray {
        tokens.reshaped(gridH, gridW, 2, 2, channels).transposed(4, 0, 2, 1, 3).reshaped(channels, gridH * 2, gridW * 2)
    }

    /// Pads tokens [N, F] to a multiple of 32 by repeating the last row (diffusers / mflux), returning the original count.
    static func padRepeat(_ x: MLXArray) -> (MLXArray, Int) {
        let n = x.dim(0), pad = ZImagePositions.padded(n) - n
        guard pad > 0 else { return (x, n) }
        return (concatenated([x, broadcast(x[(n - 1)..<n], to: [pad, x.dim(1)])], axis: 0), n)
    }

    /// Replaces rows from `valid` on with the learned pad token.
    static func maskPad(_ x: MLXArray, valid: Int, token: MLXArray) -> MLXArray {
        let n = x.dim(0)
        guard valid < n else { return x }
        let isPad = (MLXArray(0..<n) .>= MLXArray(valid)).reshaped(n, 1)
        return MLX.where(isPad, token.asType(x.dtype), x)
    }

    /// One forward: latents [16, H/8, W/8] (any float dtype), the model time t (1 − σ, before the ×1000 scale),
    /// caption features [L, 2560] → velocity in diffusers' sign (the pipeline's `-model_output`), [16, H/8, W/8] in the
    /// weights' dtype.
    public func callAsFunction(_ latents: MLXArray, t: Float, caption: MLXArray, rope: ZImageRopeTables, trace: ((String, MLXArray) -> Void)? = nil)
        -> MLXArray
    {
        let dtype = xEmbedder.weight.dtype
        let gridH = latents.dim(1) / 2, gridW = latents.dim(2) / 2
        let temb = tEmbedder(MLXArray([t * config.tScale]))
        trace?("t_emb", temb)

        let (xTokens, xValid) = Self.padRepeat(Self.patchify(latents.asType(dtype)))
        var x = Self.maskPad(xEmbedder(xTokens), valid: xValid, token: xPadToken)[.newAxis]
        for block in noiseRefiner { x = block(x, cos: rope.image.cos, sin: rope.image.sin, t: temb) }
        trace?("noise_refined", x)

        let (capTokens, capValid) = Self.padRepeat(caption.asType(dtype))
        var cap = Self.maskPad(capLinear(capNorm(capTokens)), valid: capValid, token: capPadToken)[.newAxis]
        for block in contextRefiner { cap = block(cap, cos: rope.caption.cos, sin: rope.caption.sin, t: nil) }
        trace?("context_refined", cap)

        let imageLength = x.dim(1)
        var u = concatenated([x, cap], axis: 1)
        for (i, block) in layers.enumerated() {
            u = block(u, cos: rope.unified.cos, sin: rope.unified.sin, t: temb)
            trace?("layer-\(i)", u)
        }
        let out = finalLayer(u[0..., ..<imageLength], t: temb) // [1, image tokens, 64]
        return -Self.unpatchify(out[0, ..<(gridH * gridW)], gridH: gridH, gridW: gridW, channels: config.inChannels)
    }
}
