// SPDX-License-Identifier: Apache-2.0
// Port of Solv3R (https://github.com/ubc-vision/solv3r, Apache-2.0), itself adapted from NVIDIA's DVLT (Apache-2.0),
// DINOv2 (Meta, Apache-2.0) and MoGe (Microsoft, MIT); see PORTED-FROM.md.
import Foundation
import MLX
import MLXFast
import MLXNN
import MLXDA3

/// Sizes of the released Solv3R network (solv3r/network/network.py). `lab` shrinks widths for wiring tests.
public struct Solv3RConfig: Sendable, Equatable {
    public var patchSize = 14
    public var embedDim = 768
    public var depth = 12
    public var numHeads = 12
    public var registers = 4
    public var headDim = 384
    public var headDepth = 2
    public var headHeads = 6
    public var upsample = [256, 128, 64]
    public var lastConv = 32
    public var posEmbedGrid = 37
    public var decodeChunk = 8
    public init() {}
    public static let released = Solv3RConfig()
    public static var lab: Solv3RConfig {
        var c = Solv3RConfig()
        c.embedDim = 64; c.depth = 2; c.numHeads = 2; c.headDim = 64; c.headDepth = 1; c.headHeads = 2
        c.upsample = [32, 16, 8]; c.lastConv = 8; c.posEmbedGrid = 4
        return c
    }
    /// Tokens per view before the patches: one camera token and the registers.
    public var patchStart: Int { 1 + registers }
}

// MARK: - Encoder (DINOv2 ViT-B/14 with 4 registers, frozen from DVLT)

public final class Solv3REncoder: Module {
    let config: Solv3RConfig
    @ModuleInfo(key: "patch_embed") var patchEmbed: PatchEmbed
    @ParameterInfo(key: "cls_token") var clsToken: MLXArray
    @ParameterInfo(key: "pos_embed") var posEmbed: MLXArray
    @ParameterInfo(key: "register_tokens") var registerTokens: MLXArray
    @ModuleInfo(key: "blocks") var blocks: [DA3Block]
    /// Boxed so the cache is not reflected as module parameters.
    final class Cache { var values: [String: MLXArray] = [:] }
    private let posCache = Cache()

    init(_ c: Solv3RConfig) {
        config = c
        _patchEmbed.wrappedValue = PatchEmbed(imgSize: c.posEmbedGrid * c.patchSize, patchSize: c.patchSize, inChannels: 3, embedDim: c.embedDim)
        _clsToken.wrappedValue = MLXArray.zeros([1, 1, c.embedDim])
        _posEmbed.wrappedValue = MLXArray.zeros([1, c.posEmbedGrid * c.posEmbedGrid + 1, c.embedDim])
        _registerTokens.wrappedValue = MLXArray.zeros([1, c.registers, c.embedDim])
        _blocks.wrappedValue = (0..<c.depth).map { _ in DA3Block(dim: c.embedDim, numHeads: c.numHeads, initValues: 1.0, lnEps: 1e-6) }
    }

    /// Position embeddings for an `h0 x w0` patch grid: DINOv2's bicubic resize with antialiasing (torch
    /// `interpolate(mode="bicubic", antialias=True, size=(h0, w0))`), in float32 from the stored parameter.
    public func interpolatedPosEmbed(h0: Int, w0: Int) -> MLXArray {
        let key = "\(h0)x\(w0)"
        if let cached = posCache.values[key] { return cached }
        let m = config.posEmbedGrid, dim = config.embedDim
        let pe = posEmbed.asType(.float32)
        let cls = pe[0..., ..<1]
        var patch = pe[0..., 1...].reshaped([m, m, dim])
        if !(h0 == m && w0 == m) {
            let rows = MLXArray(Solv3RResample.weights(input: m, output: h0, filter: .bicubic), [h0, m])
            let cols = MLXArray(Solv3RResample.weights(input: m, output: w0, filter: .bicubic), [w0, m])
            patch = matmul(rows, patch.reshaped([m, m * dim])).reshaped([h0, m, dim])
            patch = matmul(cols, patch.transposed(1, 0, 2).reshaped([m, h0 * dim])).reshaped([w0, h0, dim]).transposed(1, 0, 2)
        }
        let result = concatenated([cls, patch.reshaped([1, h0 * w0, dim])], axis: 1)
        eval(result)
        posCache.values[key] = result
        return result
    }

    /// Normalized images `(B, H, W, 3)` -> patch tokens `(B, H/14 * W/14, C)` after the affine-free LayerNorm.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), h0 = x.dim(1) / config.patchSize, w0 = x.dim(2) / config.patchSize
        var t = patchEmbed(x)
        let dt = t.dtype
        let pe = interpolatedPosEmbed(h0: h0, w0: w0)
        t = concatenated([broadcast(clsToken.asType(dt), to: [b, 1, config.embedDim]), t], axis: 1) + pe.asType(dt)
        t = concatenated([t[0..., ..<1], broadcast(registerTokens.asType(dt), to: [b, config.registers, config.embedDim]), t[0..., 1...]], axis: 1)
        for block in blocks { t = block(t) }
        return MLXFast.layerNorm(t, eps: 1e-5)[0..., (config.registers + 1)...]
    }
}

// MARK: - Solver block

/// Pre-norm attention + MLP with constant gates `(3, C)`: attention residual, MLP residual, output carry.
public final class GatedAttentionBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "attn") var attn: DA3Attention
    @ModuleInfo(key: "ls1") var ls1: LayerScale
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: Mlp
    @ModuleInfo(key: "ls2") var ls2: LayerScale

    init(dim: Int, heads: Int, rope: RotaryPositionEmbedding2D?) {
        _norm1.wrappedValue = LayerNorm(dimensions: dim)
        _attn.wrappedValue = DA3Attention(dim: dim, numHeads: heads, qkNorm: true, rope: rope)
        _ls1.wrappedValue = LayerScale(dim, initValues: 0.01)
        _norm2.wrappedValue = LayerNorm(dimensions: dim)
        _mlp.wrappedValue = Mlp(inFeatures: dim, hiddenFeatures: dim * 4)
        _ls2.wrappedValue = LayerScale(dim, initValues: 0.01)
    }

    func callAsFunction(_ x: MLXArray, gates: MLXArray, pos: MLXArray? = nil, maxPosition: Int? = nil) -> MLXArray {
        let g = gates.asType(x.dtype)
        var y = x + g[0] * ls1(attn(norm1(x), pos: pos, maxPosition: maxPosition))
        y += g[1] * ls2(mlp(norm2(y)))
        return g[2] * y
    }
}

/// One solver call on the states of all views: the encodings are injected, frame attention runs within each view
/// (2D RoPE), global attention across all tokens of all views (fused attention), and the whole state is rescaled to
/// a fixed RMS with one scalar. There is no step index.
public final class SolverBlock: Module {
    @ModuleInfo(key: "frame_attn") var frameAttn: GatedAttentionBlock
    @ModuleInfo(key: "global_attn") var globalAttn: GatedAttentionBlock
    @ParameterInfo(key: "g_frame") var gFrame: MLXArray
    @ParameterInfo(key: "g_global") var gGlobal: MLXArray
    @ModuleInfo(key: "inj") var inj: Linear
    @ParameterInfo(key: "target_rms") var targetRMS: MLXArray

    init(dim: Int, heads: Int, rope: RotaryPositionEmbedding2D) {
        _frameAttn.wrappedValue = GatedAttentionBlock(dim: dim, heads: heads, rope: rope)
        _globalAttn.wrappedValue = GatedAttentionBlock(dim: dim, heads: heads, rope: nil)
        _gFrame.wrappedValue = MLXArray.zeros([3, dim])
        _gGlobal.wrappedValue = MLXArray.zeros([3, dim])
        _inj.wrappedValue = Linear(dim, dim)
        _targetRMS.wrappedValue = MLXArray.ones([4])
    }

    /// The input injection: the encodings through an affine-free LayerNorm and a linear layer.
    func injection(_ x0: MLXArray) -> MLXArray { inj(MLXFast.layerNorm(x0, eps: 1e-5)) }

    /// `z (S, P, C)`, the cached injection of `x0`, `pos (S, P, 2)` -> the states after one call.
    public func callAsFunction(_ z: MLXArray, injected: MLXArray, pos: MLXArray, maxPosition: Int) -> MLXArray {
        let s = z.dim(0), p = z.dim(1), c = z.dim(2)
        let y = frameAttn(z + injected, gates: gFrame, pos: pos, maxPosition: maxPosition)
        let g = globalAttn(y.reshaped([1, s * p, c]), gates: gGlobal)
        let rms = sqrt(maximum(g.asType(.float32).square().mean(), MLXArray(Float(1e-12))))
        // The scale multiplies in float32: a near-zero state would turn it into FP16 infinity (upstream scales in BF16).
        return (g.asType(.float32) * (targetRMS[3].asType(.float32) / rms)).asType(g.dtype).reshaped([s, p, c])
    }
}

// MARK: - Output heads (frozen from DVLT)

/// The transformer shared by the dense heads: `proj_in`, pre-norm blocks with QK-norm and RoPE, final LayerNorm.
public final class HeadTrunk: Module {
    @ModuleInfo(key: "proj_in") var projIn: Linear
    @ModuleInfo(key: "blocks") var blocks: [DA3Block]
    @ModuleInfo(key: "norm") var norm: LayerNorm

    init(inDim: Int, dim: Int, depth: Int, heads: Int, rope: RotaryPositionEmbedding2D) {
        _projIn.wrappedValue = Linear(inDim, dim)
        _blocks.wrappedValue = (0..<depth).map { _ in DA3Block(dim: dim, numHeads: heads, initValues: nil, qkNorm: true, rope: rope, lnEps: 1e-5) }
        _norm.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-5)
    }

    /// Features before the final norm; token 0 feeds the camera head.
    func tokens(_ x: MLXArray, pos: MLXArray, maxPosition: Int) -> MLXArray {
        var h = projIn(x)
        for block in blocks { h = block(h, pos: pos, maxPosition: maxPosition) }
        return h
    }
}

/// Ray head: per-patch linear to `6 x 14 x 14` values and a pixel shuffle, in float32 as upstream (autocast off).
public final class RayHead: Module {
    @ModuleInfo(key: "trunk") var trunk: HeadTrunk
    @ModuleInfo(key: "head") var head: Linear
    let patch: Int

    init(_ c: Solv3RConfig, rope: RotaryPositionEmbedding2D) {
        patch = c.patchSize
        _trunk.wrappedValue = HeadTrunk(inDim: c.embedDim, dim: c.headDim, depth: c.headDepth, heads: c.headHeads, rope: rope)
        _head.wrappedValue = Linear(c.headDim, 6 * c.patchSize * c.patchSize)
    }

    /// Patch features `(B, ph*pw, D)` -> rays `(B, H, W, 6)` (direction, origin), float32.
    func dense(_ x: MLXArray, ph: Int, pw: Int) -> MLXArray {
        let b = x.dim(0), r = patch
        var y = matmul(x.asType(.float32), head.weight.asType(.float32).T)
        if let bias = head.bias { y += bias.asType(.float32) }
        // torch pixel_shuffle: out[c, h*r+i, w*r+j] = in[c*r*r + i*r + j, h, w]
        return y.reshaped([b, ph, pw, 6, r, r]).transposed(0, 1, 4, 2, 5, 3).reshaped([b, ph * r, pw * r, 6])
    }
}

/// GroupNorm statistics in float32 (MoGe's ResidualConvBlock norms), NHWC.
public final class Solv3RGroupNorm: Module {
    let groups: Int
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "bias") var bias: MLXArray
    init(groups: Int, channels: Int) {
        self.groups = groups
        _weight.wrappedValue = MLXArray.ones([channels])
        _bias.wrappedValue = MLXArray.zeros([channels])
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), h = x.dim(1), w = x.dim(2), c = x.dim(3)
        let g = x.asType(.float32).reshaped([b, h * w, groups, c / groups])
        let mean = g.mean(axes: [1, 3], keepDims: true)
        let variance = (g - mean).square().mean(axes: [1, 3], keepDims: true)
        let n = ((g - mean) * rsqrt(variance + 1e-5)).reshaped([b, h, w, c])
        return (n * weight.asType(.float32) + bias.asType(.float32)).asType(x.dtype)
    }
}

/// 3x3 convolution with replicate padding (`padding_mode="replicate"`).
func replicateConv(_ conv: Conv2d, _ x: MLXArray) -> MLXArray {
    conv(padded(x, widths: [0, .init((1, 1)), .init((1, 1)), 0], mode: .edge))
}

public final class ResidualConvBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: Solv3RGroupNorm
    @ModuleInfo(key: "conv1") var conv1: Conv2d
    @ModuleInfo(key: "norm2") var norm2: Solv3RGroupNorm
    @ModuleInfo(key: "conv2") var conv2: Conv2d
    init(channels: Int, hidden: Int) {
        _norm1.wrappedValue = Solv3RGroupNorm(groups: 1, channels: channels)
        _conv1.wrappedValue = Conv2d(inputChannels: channels, outputChannels: hidden, kernelSize: 3)
        _norm2.wrappedValue = Solv3RGroupNorm(groups: max(1, hidden / 32), channels: hidden)
        _conv2.wrappedValue = Conv2d(inputChannels: hidden, outputChannels: channels, kernelSize: 3)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = replicateConv(conv1, relu(norm1(x)))
        return x + replicateConv(conv2, relu(norm2(h)))
    }
}

public final class UpsampleBlock: Module {
    @ModuleInfo(key: "up") var up: ConvTransposed2d
    @ModuleInfo(key: "conv") var conv: Conv2d
    @ModuleInfo(key: "res") var res: [ResidualConvBlock]
    init(inChannels: Int, outChannels: Int) {
        _up.wrappedValue = ConvTransposed2d(inputChannels: inChannels + 2, outputChannels: outChannels, kernelSize: 2, stride: 2)
        _conv.wrappedValue = Conv2d(inputChannels: outChannels, outputChannels: outChannels, kernelSize: 3)
        _res.wrappedValue = (0..<2).map { _ in ResidualConvBlock(channels: outChannels, hidden: 2 * outChannels) }
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = replicateConv(conv, up(x))
        for block in res { h = block(h) }
        return h
    }
}

/// MoGe-style conv depth head: three x2 upsampling stages with UV inputs, bilinear resize to the image, then a small
/// float32 output stage (upstream runs it with autocast off). Two channels: log depth and log confidence.
public final class DepthHead: Module {
    @ModuleInfo(key: "trunk") var trunk: HeadTrunk
    @ModuleInfo(key: "upsample") var upsample: [UpsampleBlock]
    @ModuleInfo(key: "out_conv1") var outConv1: Conv2d
    @ModuleInfo(key: "out_conv2") var outConv2: Conv2d

    init(_ c: Solv3RConfig, rope: RotaryPositionEmbedding2D) {
        _trunk.wrappedValue = HeadTrunk(inDim: c.embedDim, dim: c.headDim, depth: c.headDepth, heads: c.headHeads, rope: rope)
        let ins = [c.headDim] + Array(c.upsample.dropLast())
        _upsample.wrappedValue = zip(ins, c.upsample).map { UpsampleBlock(inChannels: $0, outChannels: $1) }
        _outConv1.wrappedValue = Conv2d(inputChannels: c.upsample.last! + 2, outputChannels: c.lastConv, kernelSize: 3)
        _outConv2.wrappedValue = Conv2d(inputChannels: c.lastConv, outputChannels: 2, kernelSize: 1)
    }

    /// Normed patch features `(B, ph*pw, D)` -> `(B, H, W, 2)` raw outputs, float32.
    func dense(_ x: MLXArray, ph: Int, pw: Int, height: Int, width: Int) -> MLXArray {
        let aspect = Float(width) / Float(height)
        var h = x.reshaped([x.dim(0), ph, pw, x.dim(2)])
        for block in upsample { h = block(Solv3RResample.concatUV(h, aspect: aspect)) }
        h = Solv3RResample.bilinear(h.asType(.float32), height: height, width: width)
        h = Solv3RResample.concatUV(h, aspect: aspect)
        func conv32(_ conv: Conv2d, _ x: MLXArray, pad: Bool) -> MLXArray {
            let input = pad ? padded(x, widths: [0, .init((1, 1)), .init((1, 1)), 0], mode: .edge) : x
            var y = conv2d(input, conv.weight.asType(.float32))
            if let bias = conv.bias { y += bias.asType(.float32) }
            return y
        }
        return conv32(outConv2, relu(conv32(outConv1, h, pad: true)), pad: false)
    }
}

public final class CameraHead: Module {
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    @ModuleInfo(key: "fc_pose") var fcPose: Linear
    init(dim: Int) {
        _norm.wrappedValue = LayerNorm(dimensions: dim)
        _fc1.wrappedValue = Linear(dim, dim)
        _fc2.wrappedValue = Linear(dim, dim)
        _fcPose.wrappedValue = Linear(dim, 9)
    }
    /// Camera tokens `(N, D)` -> pose encodings `(N, 9)`: translation, quaternion (xyzw), vertical/horizontal FoV.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = relu(fc2(relu(fc1(norm(x))))).asType(.float32)
        var pose = matmul(h, fcPose.weight.asType(.float32).T)
        if let bias = fcPose.bias { pose += bias.asType(.float32) }
        return concatenated([pose[0..., ..<7], relu(pose[0..., 7...])], axis: 1)
    }
}

// MARK: - Network

/// Encoded views: `x0 (S, P, C)` start tokens, `pos (S, P, 2)` RoPE positions, images of size `height x width`.
public struct Solv3RContext {
    public let x0: MLXArray
    public let injected: MLXArray
    public let pos: MLXArray
    public let height: Int
    public let width: Int
    public let maxPosition: Int
    public var views: Int { x0.dim(0) }
}

/// Decoded outputs, float32: depth `(S, H, W)`, confidence `(S, H, W)`, rays `(S, H, W, 6)`, world points
/// `(S, H, W, 3)` (ray origin + direction x depth, frame of view 0), pose encodings `(S, 9)`.
public struct Solv3ROutputs {
    public var depth: MLXArray
    public var confidence: MLXArray
    public var rays: MLXArray
    public var points: MLXArray
    public var poseEncoding: MLXArray
}

public final class Solv3RNetwork: Module {
    public let config: Solv3RConfig
    let rope = RotaryPositionEmbedding2D(frequency: 100)
    @ModuleInfo(key: "encoder") var encoder: Solv3REncoder
    @ParameterInfo(key: "camera_token") var cameraToken: MLXArray
    @ParameterInfo(key: "register_token") var registerToken: MLXArray
    @ModuleInfo(key: "block") public var block: SolverBlock
    @ModuleInfo(key: "ray_head") var rayHead: RayHead
    @ModuleInfo(key: "depth_head") var depthHead: DepthHead
    @ModuleInfo(key: "camera_head") var cameraHead: CameraHead

    public init(_ c: Solv3RConfig = .released) {
        config = c
        _encoder.wrappedValue = Solv3REncoder(c)
        _cameraToken.wrappedValue = MLXArray.zeros([1, 2, 1, c.embedDim])
        _registerToken.wrappedValue = MLXArray.zeros([1, 1, c.registers, c.embedDim])
        _block.wrappedValue = SolverBlock(dim: c.embedDim, heads: c.numHeads, rope: rope)
        _rayHead.wrappedValue = RayHead(c, rope: rope)
        _depthHead.wrappedValue = DepthHead(c, rope: rope)
        _cameraHead.wrappedValue = CameraHead(dim: c.headDim)
    }

    /// Images `(S, H, W, 3)` in [0, 1] -> patch tokens `(S, N, C)`, in chunks of `chunk` views.
    public func encodeImages(_ images: MLXArray, chunk: Int = 8, checkpoint: () throws -> Void = {}) rethrows -> MLXArray {
        let mean = MLXArray([Float(0.485), 0.456, 0.406]), std = MLXArray([Float(0.229), 0.224, 0.225])
        var parts: [MLXArray] = []
        for start in stride(from: 0, to: images.dim(0), by: chunk) {
            try checkpoint()
            let x = ((images[start..<min(images.dim(0), start + chunk)].asType(.float32) - mean) / std).asType(.float16)
            let t = encoder(x)
            eval(t)
            parts.append(t)
        }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
    }

    /// Camera and register tokens `(S, 5, C)`; with `referenceFirst`, view 0 takes the reference camera token.
    public func viewTokens(_ s: Int, referenceFirst: Bool = true, dtype: DType = .float16) -> MLXArray {
        let reg = broadcast(registerToken[0], to: [s, config.registers, config.embedDim])
        let ref = cameraToken[0, 0], other = cameraToken[0, 1]
        let cams =
            referenceFirst && s == 1
            ? ref.expandedDimensions(axis: 0)
            : referenceFirst
                ? concatenated([ref.expandedDimensions(axis: 0), broadcast(other.expandedDimensions(axis: 0), to: [s - 1, 1, config.embedDim])], axis: 0)
                : broadcast(other.expandedDimensions(axis: 0), to: [s, 1, config.embedDim])
        return concatenated([cams, reg], axis: 1).asType(dtype)
    }

    /// `(S, P, 2)` positions: the patch grid (y, x) from 1; the camera and register tokens at 0.
    public func ropePositions(_ s: Int, height: Int, width: Int) -> MLXArray {
        let ph = height / config.patchSize, pw = width / config.patchSize
        var values = [Int32](repeating: 0, count: config.patchStart * 2)
        for y in 0..<ph { for x in 0..<pw { values.append(Int32(y + 1)); values.append(Int32(x + 1)) } }
        let one = MLXArray(values, [1, config.patchStart + ph * pw, 2])
        return broadcast(one, to: [s, config.patchStart + ph * pw, 2])
    }

    /// Context from patch tokens: `x0 = [view tokens, patch tokens]`.
    public func context(tokens: MLXArray, height: Int, width: Int, referenceFirst: Bool = true) -> Solv3RContext {
        let s = tokens.dim(0)
        let x0 = concatenated([viewTokens(s, referenceFirst: referenceFirst, dtype: tokens.dtype), tokens], axis: 1)
        let injected = block.injection(x0)
        eval(x0, injected)
        let maxPosition = max(height, width) / config.patchSize + 1
        return Solv3RContext(x0: x0, injected: injected, pos: ropePositions(s, height: height, width: width), height: height, width: width, maxPosition: maxPosition)
    }

    /// One solver call.
    public func step(_ z: MLXArray, _ ctx: Solv3RContext) -> MLXArray {
        block(z, injected: ctx.injected, pos: ctx.pos, maxPosition: ctx.maxPosition)
    }

    /// Dense outputs and pose encodings of every view, in chunks of `decodeChunk` views.
    public func decode(_ z: MLXArray, _ ctx: Solv3RContext, checkpoint: () throws -> Void = {}) rethrows -> Solv3ROutputs {
        let s = z.dim(0), ps = config.patchSize, ph = ctx.height / ps, pw = ctx.width / ps
        var depth: [MLXArray] = [], conf: [MLXArray] = [], rays: [MLXArray] = [], camTokens: [MLXArray] = []
        for start in stride(from: 0, to: s, by: config.decodeChunk) {
            try checkpoint()
            let range = start..<min(s, start + config.decodeChunk)
            let f = z[range], p = ctx.pos[range]
            let rayFeatures = rayHead.trunk.tokens(f, pos: p, maxPosition: ctx.maxPosition)
            let ray = rayHead.dense(rayHead.trunk.norm(rayFeatures)[0..., config.patchStart...], ph: ph, pw: pw)
            let depthFeatures = depthHead.trunk.tokens(f, pos: p, maxPosition: ctx.maxPosition)
            let raw = depthHead.dense(depthHead.trunk.norm(depthFeatures)[0..., config.patchStart...], ph: ph, pw: pw, height: ctx.height, width: ctx.width)
            let d = exp(minimum(raw[.ellipsis, 0], MLXArray(Float(15)))), c = exp(minimum(raw[.ellipsis, 1], MLXArray(Float(15)))) + 1
            let cam = rayFeatures[0..., 0]
            eval(ray, d, c, cam)
            rays.append(ray); depth.append(d); conf.append(c); camTokens.append(cam)
        }
        func cat(_ xs: [MLXArray]) -> MLXArray { xs.count == 1 ? xs[0] : concatenated(xs, axis: 0) }
        let r = cat(rays), d = cat(depth)
        let points = r[.ellipsis, 3..<6] + r[.ellipsis, 0..<3] * d.expandedDimensions(axis: -1)
        let pose = cameraHead(cat(camTokens))
        eval(points, pose)
        return Solv3ROutputs(depth: d, confidence: cat(conf), rays: r, points: points, poseEncoding: pose)
    }

    /// Head internals for parity checks: ray-head and depth-head transformer features `(S, P, D)` before the norm.
    public func headTokens(_ z: MLXArray, _ ctx: Solv3RContext) -> (ray: MLXArray, depth: MLXArray) {
        (rayHead.trunk.tokens(z, pos: ctx.pos, maxPosition: ctx.maxPosition), depthHead.trunk.tokens(z, pos: ctx.pos, maxPosition: ctx.maxPosition))
    }
}
