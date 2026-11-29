// SPDX-License-Identifier: Apache-2.0. MLX-Swift port of kopperx/RelayVSR @ e8567733 (see PORTED-FROM.md).
// The keyframe model: Wan2.2-TI2V-5B (LoRA merged, one-step distilled) as RelayVSR's `WanTransformer3DModel` runs it in
// streaming mode (`refvsr_inference/models/wan/transformer.py`, `sampling.py`). Module names and parameter paths follow
// the checkpoint (`blocks.N.attn1.to_q`, `condition_embedder.time_embedder.linear_1`, `lq_proj.conv2`, ...).
// Layout: latents and images channels-last; tokens (h, w)-major as the maker's `flatten(2).transpose(1, 2)`.
// The one timestep (t = 1000, σ = 1) makes the time embedding, block modulations and text K/V constants: `prepare`
// computes them once. One streaming call = one keyframe; its self-attention K/V go into a ring of
// `temporalContext` keyframes whose RoPE follows the true keyframe in each slot (positions relative to
// max(0, frame − trainingFrames + 1)).
import Foundation
import MLX
import MLXFast
import MLXNN

public struct WanConfig: Sendable {
    public var dim = 3072, heads = 24, layers = 30, ffnDim = 14336, inChannels = 48, outChannels = 48
    public var textDim = 4096, freqDim = 256, lqHidden1 = 768, lqHidden2 = 3072
    public var spatialWindow = (22, 40), temporalContext = 4, trainingFrames = 8
    public var eps: Float = 1e-6
    public var headDim: Int { dim / heads }
    public init() {}
    /// A miniature for plumbing tests (head dim stays 128 for the RoPE split).
    public static func tiny() -> WanConfig {
        var c = WanConfig()
        c.dim = 128; c.heads = 1; c.layers = 1; c.ffnDim = 256; c.textDim = 64; c.freqDim = 32; c.lqHidden1 = 32; c.lqHidden2 = 64
        c.spatialWindow = (2, 3)
        return c
    }
}

final class WanAttention: Module {
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "to_out") var toOut: [Linear]
    @ModuleInfo(key: "norm_q") var normQ: RMSNormLayer
    @ModuleInfo(key: "norm_k") var normK: RMSNormLayer
    init(_ dim: Int, eps: Float) {
        _toQ.wrappedValue = Linear(dim, dim); _toK.wrappedValue = Linear(dim, dim); _toV.wrappedValue = Linear(dim, dim)
        _toOut.wrappedValue = [Linear(dim, dim)]
        _normQ.wrappedValue = RMSNormLayer(dim, eps: eps); _normK.wrappedValue = RMSNormLayer(dim, eps: eps)
    }
}

/// diffusers `FeedForward(activation_fn="gelu-approximate")`: `net.0.proj`, GELU(tanh), `net.2`.
/// diffusers `GELU(approximate="tanh")`: its projection, then the activation.
final class WanFFNIn: Module, UnaryLayer {
    @ModuleInfo var proj: Linear
    init(_ dim: Int, _ hidden: Int) { _proj.wrappedValue = Linear(dim, hidden) }
    func callAsFunction(_ x: MLXArray) -> MLXArray { geluApproximate(proj(x)) }
}

final class WanFFN: Module, UnaryLayer {
    @ModuleInfo var net: [UnaryLayer]
    init(_ dim: Int, _ hidden: Int) { _net.wrappedValue = [WanFFNIn(dim, hidden), Identity(), Linear(hidden, dim)] }
    func callAsFunction(_ x: MLXArray) -> MLXArray { net.reduce(x) { $1($0) } }
}

final class WanBlock: Module {
    @ModuleInfo var attn1: WanAttention
    @ModuleInfo var attn2: WanAttention
    @ModuleInfo var norm2: LayerNorm
    @ModuleInfo var ffn: WanFFN
    @ParameterInfo(key: "scale_shift_table") var scaleShiftTable: MLXArray
    // Constants filled by `prepare`: modulations [6, dim] fp32 and the text K/V [1, heads, L, headDim].
    var modulation: MLXArray?
    var textKV: (MLXArray, MLXArray)?
    init(_ c: WanConfig) {
        _attn1.wrappedValue = WanAttention(c.dim, eps: c.eps); _attn2.wrappedValue = WanAttention(c.dim, eps: c.eps)
        _norm2.wrappedValue = LayerNorm(dimensions: c.dim, eps: c.eps, affine: true)
        _ffn.wrappedValue = WanFFN(c.dim, c.ffnDim)
        _scaleShiftTable.wrappedValue = MLXArray.zeros([1, 6, c.dim])
    }
}

/// `LQ4xProj`: pixel-unshuffle 16, 1×1 conv, RMSNorm2d, SiLU, 3×3 stride-2 conv, RMSNorm2d, SiLU, Linear.
final class WanLQProj: Module {
    @ModuleInfo var conv1: Conv2d
    @ModuleInfo var norm1: RMSNormLayer
    @ModuleInfo var conv2: Conv2d
    @ModuleInfo var norm2: RMSNormLayer
    @ModuleInfo(key: "out_proj") var outProj: Linear
    init(_ c: WanConfig) {
        _conv1.wrappedValue = Conv2d(inputChannels: 768, outputChannels: c.lqHidden1, kernelSize: 1)
        _norm1.wrappedValue = RMSNormLayer(c.lqHidden1, eps: 1e-6)
        _conv2.wrappedValue = Conv2d(inputChannels: c.lqHidden1, outputChannels: c.lqHidden2, kernelSize: 3, stride: 2, padding: 1)
        _norm2.wrappedValue = RMSNormLayer(c.lqHidden2, eps: 1e-6)
        _outProj.wrappedValue = Linear(c.lqHidden2, c.dim)
    }
    /// x: (1, 4H, 4W, 3) in [−1, 1] → tokens (1, H/8 · W/8, dim).
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (b, h, w) = (x.dim(0), x.dim(1) / 16, x.dim(2) / 16)
        // "b c (h ph) (w pw) -> b (c ph pw) h w": channel index c·256 + ph·16 + pw.
        var y = x.reshaped([b, h, 16, w, 16, 3]).transposed(0, 1, 3, 5, 2, 4).reshaped([b, h, w, 768])
        y = silu(norm1(conv1(y)))
        y = silu(norm2(conv2(y)))
        return outProj(y.reshaped([b, -1, y.dim(3)]))
    }
}

final class WanTimeEmbedder: Module {
    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo(key: "linear_2") var linear2: Linear
    init(_ inDim: Int, _ dim: Int) { _linear1.wrappedValue = Linear(inDim, dim); _linear2.wrappedValue = Linear(dim, dim) }
}

final class WanConditionEmbedder: Module {
    @ModuleInfo(key: "time_embedder") var timeEmbedder: WanTimeEmbedder
    @ModuleInfo(key: "time_proj") var timeProj: Linear
    @ModuleInfo(key: "text_embedder") var textEmbedder: WanTimeEmbedder
    init(_ c: WanConfig) {
        _timeEmbedder.wrappedValue = WanTimeEmbedder(c.freqDim, c.dim)
        _timeProj.wrappedValue = Linear(c.dim, 6 * c.dim)
        _textEmbedder.wrappedValue = WanTimeEmbedder(c.textDim, c.dim)
    }
}

/// The streaming state of one clip: per block a ring of `temporalContext` keyframes' normalised, unrotated K/V.
public final class WanStreamState {
    var keys: [[MLXArray?]], values: [[MLXArray?]]
    public private(set) var frame = 0
    init(blocks: Int, window: Int) {
        keys = .init(repeating: .init(repeating: nil, count: window), count: blocks); values = keys
    }
    func advance() { frame += 1 }
}

public final class WanDiT: Module {
    public let config: WanConfig
    @ModuleInfo(key: "patch_embedding") var patchEmbedding: Linear
    @ModuleInfo(key: "condition_embedder") var conditionEmbedder: WanConditionEmbedder
    @ModuleInfo var blocks: [WanBlock]
    @ModuleInfo(key: "proj_out") var projOut: Linear
    @ParameterInfo(key: "scale_shift_table") var scaleShiftTable: MLXArray
    @ModuleInfo(key: "lq_proj") var lqProj: WanLQProj
    /// Output-head modulation (shift, scale) [2, dim] fp32, filled by `prepare`.
    var headModulation: MLXArray?
    /// The last `prepare`'s (temb, timestep projection, projected text), kept for checks.
    public private(set) var constants: (temb: MLXArray, timestepProj: MLXArray, text: MLXArray)?
    private var plans: [String: WindowPlan] = [:]
    /// When set, `residualPeak` keeps the largest |x| of the residual stream (before the cast back to the compute
    /// dtype) over every block update since it was last cleared: the FP16 headroom check (FP16 tops out at 65504).
    public var monitorResiduals = false
    public var residualPeak: MLXArray?

    private func track(_ x: MLXArray) {
        guard monitorResiduals else { return }
        let peak = MLX.abs(x).max().asType(.float32)
        residualPeak = residualPeak.map { MLX.maximum($0, peak) } ?? peak
    }

    public init(_ c: WanConfig = WanConfig()) {
        config = c
        // Conv3d (1, 2, 2) stride (1, 2, 2) as a Linear over (c, ph, pw) patches; weight reshaped at load.
        _patchEmbedding.wrappedValue = Linear(c.inChannels * 4, c.dim)
        _conditionEmbedder.wrappedValue = WanConditionEmbedder(c)
        _blocks.wrappedValue = (0..<c.layers).map { _ in WanBlock(c) }
        _projOut.wrappedValue = Linear(c.dim, c.outChannels * 4)
        _scaleShiftTable.wrappedValue = MLXArray.zeros([1, 2, c.dim])
        _lqProj.wrappedValue = WanLQProj(c)
    }

    public var blockCount: Int { blocks.count }
    public func makeState() -> WanStreamState { WanStreamState(blocks: blocks.count, window: config.temporalContext) }

    /// diffusers `Timesteps(flip_sin_to_cos=True, downscale_freq_shift=0)` of one timestep: [1, freqDim] (cos | sin).
    static func sinusoid(_ t: Double, dim: Int) -> MLXArray {
        let half = dim / 2
        let f = (0..<half).map { exp(-log(10000.0) * Double($0) / Double(half)) * t }
        return MLXArray((f.map { Float(cos($0)) } + f.map { Float(sin($0)) }), [1, dim])
    }

    /// Constants of the single step at t = 1000 and the fixed prompt (prompt: [1, L, textDim]).
    /// Returns (temb, timestepProj [6, dim], text) for checking against the maker's conditioning cache.
    @discardableResult
    public func prepare(prompt: MLXArray, timestep: Double = 1000) -> (temb: MLXArray, timestepProj: MLXArray, text: MLXArray) {
        let dtype = projOut.weight.dtype
        let te = conditionEmbedder.timeEmbedder
        let temb = te.linear2(silu(te.linear1(Self.sinusoid(timestep, dim: config.freqDim).asType(te.linear1.weight.dtype)))).asType(dtype)
        let proj = conditionEmbedder.timeProj(silu(temb)).reshaped([6, config.dim])
        let tx = conditionEmbedder.textEmbedder
        let text = tx.linear2(geluApproximate(tx.linear1(prompt.asType(dtype))))
        let (h, d) = (config.heads, config.headDim)
        for block in blocks {
            block.modulation = block.scaleShiftTable.reshaped([6, config.dim]).asType(.float32) + proj.asType(.float32)
            let k = block.attn2.normK(block.attn2.toK(text)), v = block.attn2.toV(text)
            block.textKV = (k.reshaped([1, -1, h, d]).transposed(0, 2, 1, 3), v.reshaped([1, -1, h, d]).transposed(0, 2, 1, 3))
            eval(block.modulation!, block.textKV!.0, block.textKV!.1)
        }
        // The maker adds the head table and temb in the compute dtype (both 16-bit), unlike the blocks' fp32 sum.
        headModulation = (scaleShiftTable.reshaped([2, config.dim]).asType(dtype) + temb).asType(.float32)
        eval(headModulation!, temb, proj, text)
        constants = (temb, proj, text)
        return (temb, proj, text)
    }

    /// Wan RoPE tables (temporal 44 | height 42 | width 42 of the 128-wide head) for one keyframe at position `t`.
    func rope(t: Int, height: Int, width: Int) -> (MLXArray, MLXArray) {
        let d = config.headDim, hw = 2 * (d / 6)
        return Rope.tables(positions: Rope.grid(t: t, height: height, width: width), dims: (d - 2 * hw, hw, hw))
    }

    /// One keyframe: `lq` the 4× bilinear-upsampled LR frame (1, 4H, 4W, 3) in [−1, 1]; `noise` (1, H/4, W/4, 48) fp32.
    /// Returns the model prediction (1, H/4, W/4, 48) in the compute dtype; the latent is noise − prediction.
    public func step(lq: MLXArray, noise: MLXArray, state: WanStreamState, taps: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        guard let head = headModulation else { preconditionFailure("WanDiT.prepare must run first") }
        let dtype = projOut.weight.dtype, c = config
        let (lh, lw) = (noise.dim(1), noise.dim(2)), (th, tw) = (lh / 2, lw / 2), n = th * tw
        // Patchify: (1, h, 2, w, 2, C) → (1, h·w, C·4) in (c, ph, pw) order, as the Conv3d weight flattens.
        let patches = noise.asType(dtype).reshaped([1, th, 2, tw, 2, c.inChannels]).transposed(0, 1, 3, 5, 2, 4).reshaped([1, n, c.inChannels * 4])
        let lqTokens = lqProj(lq.asType(dtype))
        taps?("lq_proj", lqTokens)
        var x = patchEmbedding(patches) + lqTokens

        let frame = state.frame, window = c.temporalContext
        let valid = min(frame + 1, window), origin = max(0, frame - c.trainingFrames + 1)
        let slot = frame % window
        let frameIDs = (0..<valid).map { s in frame - ((frame - s) % window) }
        let qRope = rope(t: frame - origin, height: th, width: tw)
        let kRopes = frameIDs.map { rope(t: $0 - origin, height: th, width: tw) }
        let spatialLocal = c.spatialWindow.0 < th || c.spatialWindow.1 < tw
        var plan: WindowPlan?
        if spatialLocal {
            let key = "\(th)x\(tw)x\(valid)"
            if plans[key] == nil {
                let w = SpatialWindow(c.spatialWindow.0, c.spatialWindow.1, .clamped)
                plans[key] = WindowPlan(height: th, width: tw, planes: .init(repeating: w, count: valid))
            }
            plan = plans[key]
        }
        let (h, d) = (c.heads, c.headDim), scale = 1 / Float(d).squareRoot()
        for (index, block) in blocks.enumerated() {
            let m = block.modulation!
            // 1. Self-attention over the ring of keyframes.
            let nx = (layerNorm32(x, eps: c.eps) * (1 + m[1]) + m[0]).asType(dtype)
            let a = block.attn1
            let q = a.normQ(a.toQ(nx)).reshaped([1, n, h, d]).transposed(0, 2, 1, 3)
            let k = a.normK(a.toK(nx)).reshaped([1, n, h, d]).transposed(0, 2, 1, 3)
            let v = a.toV(nx).reshaped([1, n, h, d]).transposed(0, 2, 1, 3)
            state.keys[index][slot] = k; state.values[index][slot] = v
            let qr = Rope.apply(q, cos: qRope.0, sin: qRope.1)
            let ks = (0..<valid).map { Rope.apply(state.keys[index][$0]!, cos: kRopes[$0].0, sin: kRopes[$0].1) }
            let vs = (0..<valid).map { state.values[index][$0]! }
            let attended: MLXArray
            if let plan {
                attended = plan.attend(qr, keys: ks, values: vs, scale: scale)
            } else {
                attended = MLXFast.scaledDotProductAttention(
                    queries: qr, keys: concatenated(ks, axis: 2), values: concatenated(vs, axis: 2), scale: scale, mask: nil)
            }
            let o = a.toOut[0](attended.transposed(0, 2, 1, 3).reshaped([1, n, c.dim]))
            let r1 = x.asType(.float32) + o.asType(.float32) * m[2]
            track(r1)
            x = r1.asType(dtype)
            // 2. Cross-attention to the fixed prompt.
            let nx2 = layerNorm32(x, eps: c.eps, weight: block.norm2.weight, bias: block.norm2.bias).asType(dtype)
            let q2 = block.attn2.normQ(block.attn2.toQ(nx2)).reshaped([1, n, h, d]).transposed(0, 2, 1, 3)
            let (tk, tv) = block.textKV!
            let o2 = MLXFast.scaledDotProductAttention(queries: q2, keys: tk, values: tv, scale: scale, mask: nil)
            // swiftlint:disable:next shorthand_operator
            x = x + block.attn2.toOut[0](o2.transposed(0, 2, 1, 3).reshaped([1, n, c.dim]))
            track(x)
            // 3. Feed-forward.
            let nx3 = (layerNorm32(x, eps: c.eps) * (1 + m[4]) + m[3]).asType(dtype)
            let r3 = x.asType(.float32) + block.ffn(nx3).asType(.float32) * m[5]
            track(r3)
            x = r3.asType(dtype)
            if index == 0 { taps?("block0", x) }
            if index == blocks.count - 1 { taps?("block_last", x) }
        }
        state.advance()
        let out = projOut((layerNorm32(x, eps: c.eps) * (1 + head[1]) + head[0]).asType(dtype))
        // Unpatchify: (1, h, w, ph, pw, C) → (1, 2h, 2w, C).
        return out.reshaped([1, th, tw, 2, 2, c.outChannels]).transposed(0, 1, 3, 2, 4, 5).reshaped([1, lh, lw, c.outChannels])
    }
}
