// SPDX-License-Identifier: MIT
// AllTracker (Harley et al. 2025, github.com/aharley/alltracker @ c1ed462b, nets/alltracker.py and nets/blocks.py), the
// released `Net(16)` configuration: ConvNeXt-tiny encoder at 1/8, all-pairs correlation pyramid (5 levels, radius 4),
// a 4-iteration update block with temporal attention and 2-D ConvNeXt blocks, convex 8x upsampling. Channels-last.
import Foundation
import MLX
import MLXFast
import MLXNN

public struct AllTrackerConfig: Sendable {
    public var widths: [Int] // encoder stage widths
    public var depths: [Int] // encoder blocks per stage
    public var dim: Int // feature and hidden width (split 2*dim encoder output)
    public var heads: Int // temporal attention heads
    public var corrLevels: Int
    public var corrRadius: Int
    public var refineBlocks: Int
    public var window: Int // frames per window (S)

    public static let released = AllTrackerConfig(widths: [96, 192, 384], depths: [3, 3, 9], dim: 128, heads: 8, corrLevels: 5, corrRadius: 4, refineBlocks: 3, window: 16)
    /// A narrow graph with the same wiring for checks without weights.
    public static let lab = AllTrackerConfig(widths: [8, 16, 32], depths: [1, 1, 2], dim: 16, heads: 2, corrLevels: 5, corrRadius: 4, refineBlocks: 1, window: 16)

    public var corrChannels: Int { corrLevels * (2 * corrRadius + 1) * (2 * corrRadius + 1) }
}

/// ConvNeXt block (`CNBlock2d`): depthwise 7x7, LayerNorm, MLP x4 with exact GELU, layer scale, residual.
final class ConvNeXtBlock: Module {
    @ModuleInfo(key: "dwconv") var dwconv: Conv2d
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    @ParameterInfo(key: "layer_scale") var layerScale: MLXArray

    init(_ dim: Int) {
        _dwconv.wrappedValue = Conv2d(inputChannels: dim, outputChannels: dim, kernelSize: 7, padding: 3, groups: dim)
        _norm.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-6)
        _fc1.wrappedValue = Linear(dim, 4 * dim)
        _fc2.wrappedValue = Linear(4 * dim, dim)
        _layerScale.wrappedValue = MLXArray.ones([dim])
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        x + layerScale * fc2(gelu(fc1(norm(dwconv(x)))))
    }
}

final class Downsample: Module {
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "conv") var conv: Conv2d
    init(_ cin: Int, _ cout: Int, dilated: Bool) {
        _norm.wrappedValue = LayerNorm(dimensions: cin, eps: 1e-6)
        // The released net replaces ConvNeXt's second 2x2/2 downsampling by a 3x3 dilation-2 convolution (stride 8 total).
        _conv.wrappedValue =
            dilated
            ? Conv2d(inputChannels: cin, outputChannels: cout, kernelSize: 3, stride: 1, padding: 2, dilation: 2)
            : Conv2d(inputChannels: cin, outputChannels: cout, kernelSize: 2, stride: 2)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { conv(norm(x)) }
}

final class Stem: Module {
    @ModuleInfo(key: "conv") var conv: Conv2d
    @ModuleInfo(key: "norm") var norm: LayerNorm
    init(_ cout: Int) {
        _conv.wrappedValue = Conv2d(inputChannels: 3, outputChannels: cout, kernelSize: 4, stride: 4)
        _norm.wrappedValue = LayerNorm(dimensions: cout, eps: 1e-6)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { norm(conv(x)) }
}

final class Stage: Module {
    @ModuleInfo(key: "blocks") var blocks: [ConvNeXtBlock]
    init(_ width: Int, depth: Int) { _blocks.wrappedValue = (0..<depth).map { _ in ConvNeXtBlock(width) } }
}

/// Encoder: `cnn.features` -> `[N, H/8, W/8, widths[2]]`.
final class AllTrackerEncoder: Module {
    @ModuleInfo(key: "stem") var stem: Stem
    @ModuleInfo(key: "stages") var stages: [Stage]
    @ModuleInfo(key: "downs") var downs: [Downsample]

    init(_ c: AllTrackerConfig) {
        _stem.wrappedValue = Stem(c.widths[0])
        _stages.wrappedValue = zip(c.widths, c.depths).map { Stage($0, depth: $1) }
        _downs.wrappedValue = [Downsample(c.widths[0], c.widths[1], dilated: false), Downsample(c.widths[1], c.widths[2], dilated: true)]
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        var x = stem(input)
        for (i, stage) in stages.enumerated() {
            for block in stage.blocks { x = block(x) }
            if i < downs.count { x = downs[i](x) }
        }
        return x
    }
}

/// Multi-head self-attention of `AttnBlock` (to_q, to_kv, to_out; scale dim_head^-0.5).
final class TrackerAttention: Module {
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_kv") var toKV: Linear
    @ModuleInfo(key: "to_out") var toOut: Linear
    let heads: Int
    init(_ dim: Int, heads: Int) {
        self.heads = heads
        _toQ.wrappedValue = Linear(dim, dim)
        _toKV.wrappedValue = Linear(dim, 2 * dim)
        _toOut.wrappedValue = Linear(dim, dim)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let n = x.dim(0), l = x.dim(1), d = x.dim(2), dh = d / heads
        func split(_ t: MLXArray) -> MLXArray { t.reshaped([n, l, heads, dh]).transposed(0, 2, 1, 3) }
        let kv = toKV(x)
        let q = split(toQ(x)), k = split(kv[.ellipsis, ..<d]), v = split(kv[.ellipsis, d...])
        let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(dh).squareRoot(), mask: nil)
        return toOut(o.transposed(0, 2, 1, 3).reshaped([n, l, d]))
    }
}

/// `CNBlock1d` with an `AttnBlock`: per pixel, attention across the window's frames; layer scale; residual.
final class TemporalBlock: Module {
    @ModuleInfo(key: "attn") var attn: TrackerAttention
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    @ParameterInfo(key: "layer_scale") var layerScale: MLXArray

    init(_ dim: Int, heads: Int) {
        _attn.wrappedValue = TrackerAttention(dim, heads: heads)
        _norm1.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-6, affine: false)
        _norm2.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-6, affine: false)
        _fc1.wrappedValue = Linear(dim, 4 * dim)
        _fc2.wrappedValue = Linear(4 * dim, dim)
        _layerScale.wrappedValue = MLXArray.ones([dim])
    }

    /// `x`: `[B*S, H, W, C]` with frames of one window contiguous.
    func callAsFunction(_ x: MLXArray, frames s: Int) -> MLXArray {
        let bs = x.dim(0), h = x.dim(1), w = x.dim(2), c = x.dim(3), b = bs / s
        let y = x.reshaped([b, s, h, w, c]).transposed(0, 2, 3, 1, 4).reshaped([b * h * w, s, c])
        var z = y + attn(norm1(y))
        // swiftlint:disable:next shorthand_operator
        z = z + fc2(geluApproximate(fc1(norm2(z))))
        let r = y + layerScale * z
        return r.reshaped([b, h, w, s, c]).transposed(0, 3, 1, 2, 4).reshaped([bs, h, w, c])
    }
}

final class MotionEncoder: Module {
    @ModuleInfo(key: "convc1") var convc1: Conv2d
    @ModuleInfo(key: "convc2") var convc2: Conv2d
    @ModuleInfo(key: "convf1") var convf1: Conv2d
    @ModuleInfo(key: "convf2") var convf2: Conv2d
    @ModuleInfo(key: "conv") var conv: Conv2d
    init(corr: Int, dim: Int) {
        _convc1.wrappedValue = Conv2d(inputChannels: corr, outputChannels: 4 * dim, kernelSize: 1)
        _convc2.wrappedValue = Conv2d(inputChannels: 4 * dim, outputChannels: dim + dim / 2, kernelSize: 3, padding: 1)
        _convf1.wrappedValue = Conv2d(inputChannels: 2, outputChannels: 2 * dim, kernelSize: 5, padding: 2)
        _convf2.wrappedValue = Conv2d(inputChannels: 2 * dim, outputChannels: dim / 2, kernelSize: 3, padding: 1)
        _conv.wrappedValue = Conv2d(inputChannels: 2 * dim, outputChannels: dim - 2, kernelSize: 3, padding: 1)
    }
    func callAsFunction(flow: MLXArray, corr: MLXArray) -> MLXArray {
        let cor = relu(convc2(relu(convc1(corr))))
        let flo = relu(convf2(relu(convf1(flow))))
        return concatenated([relu(conv(concatenated([cor, flo], axis: -1))), flow], axis: -1)
    }
}

/// `RelUpdateBlock`: motion features, compression, [temporal, spatial] x refineBlocks, final 1x1.
final class UpdateBlock: Module {
    @ModuleInfo(key: "motion_encoder") var motionEncoder: MotionEncoder
    @ModuleInfo(key: "compressor") var compressor: Conv2d
    @ModuleInfo(key: "time") var time: [TemporalBlock]
    @ModuleInfo(key: "space") var space: [ConvNeXtBlock]
    @ModuleInfo(key: "final_conv") var finalConv: Conv2d

    init(_ c: AllTrackerConfig) {
        _motionEncoder.wrappedValue = MotionEncoder(corr: c.corrChannels, dim: c.dim)
        _compressor.wrappedValue = Conv2d(inputChannels: 3 * c.dim + 2, outputChannels: c.dim, kernelSize: 1)
        _time.wrappedValue = (0..<c.refineBlocks).map { _ in TemporalBlock(c.dim, heads: c.heads) }
        _space.wrappedValue = (0..<c.refineBlocks).map { _ in ConvNeXtBlock(c.dim) }
        _finalConv.wrappedValue = Conv2d(inputChannels: c.dim, outputChannels: c.dim, kernelSize: 1)
    }

    func callAsFunction(flowfeat: MLXArray, ctxfeat: MLXArray, visconf: MLXArray, corr: MLXArray, flow: MLXArray, frames s: Int) -> MLXArray {
        let motion = motionEncoder(flow: flow, corr: corr)
        var x = compressor(concatenated([flowfeat, ctxfeat, motion, visconf], axis: -1))
        for i in time.indices {
            x = time[i](x, frames: s)
            x = space[i](x)
        }
        return finalConv(x)
    }
}

final class TwoConvHead: Module {
    @ModuleInfo(key: "conv1") var conv1: Conv2d
    @ModuleInfo(key: "conv2") var conv2: Conv2d
    init(_ cin: Int, _ hidden: Int, _ cout: Int, secondKernel: Int) {
        _conv1.wrappedValue = Conv2d(inputChannels: cin, outputChannels: hidden, kernelSize: 3, padding: 1)
        _conv2.wrappedValue = Conv2d(inputChannels: hidden, outputChannels: cout, kernelSize: .init(secondKernel), padding: .init(secondKernel / 2))
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { conv2(relu(conv1(x))) }
}

/// Dense 2-D tracks of every pixel of frame 0.
public struct AllTrackerOutput {
    /// `[T, H, W, 2]` float32: pixel position `(x, y)` in each frame of every frame-0 pixel.
    public let tracks: MLXArray
    /// `[T, H, W]` float32 visibility and confidence in 0...1.
    public let visibility: MLXArray
    public let confidence: MLXArray
}

/// Intermediate values of the first window, for parity checks.
public final class AllTrackerTrace {
    public var fmaps: MLXArray?
    public var corr0: MLXArray?
    public var flowfeat0: MLXArray?
    public var flows8: [MLXArray] = []
    public var visconfs8: [MLXArray] = []
    public init() {}
}

public final class AllTrackerNetwork: Module {
    public let config: AllTrackerConfig
    @ModuleInfo(key: "encoder") var encoder: AllTrackerEncoder
    @ModuleInfo(key: "dot_conv") var dotConv: Conv2d
    @ModuleInfo(key: "update_block") var updateBlock: UpdateBlock
    @ModuleInfo(key: "flow_head") var flowHead: TwoConvHead
    @ModuleInfo(key: "visconf_head") var visconfHead: TwoConvHead
    @ModuleInfo(key: "upsample_weight") var upsampleWeight: TwoConvHead
    @ParameterInfo(key: "time_emb") var timeEmb: MLXArray

    public init(_ c: AllTrackerConfig = .released) {
        config = c
        _encoder.wrappedValue = AllTrackerEncoder(c)
        _dotConv.wrappedValue = Conv2d(inputChannels: c.widths[2], outputChannels: 2 * c.dim, kernelSize: 1)
        _updateBlock.wrappedValue = UpdateBlock(c)
        _flowHead.wrappedValue = TwoConvHead(c.dim, 2 * c.dim, 2, secondKernel: 3)
        _visconfHead.wrappedValue = TwoConvHead(c.dim, 2 * c.dim, 2, secondKernel: 3)
        _upsampleWeight.wrappedValue = TwoConvHead(c.dim, 2 * c.dim, 64 * 9, secondKernel: 1)
        _timeEmb.wrappedValue = AllTrackerNetwork.sincos(dim: c.dim, positions: c.window)
    }

    /// `get_1d_sincos_pos_embed_from_grid`: `[1, S, D]` of `[sin(p w_k), cos(p w_k)]`, `w_k = 10000^(-2k/D)`.
    static func sincos(dim: Int, positions: Int) -> MLXArray {
        var values = [Float](repeating: 0, count: positions * dim)
        for p in 0..<positions {
            for k in 0..<(dim / 2) {
                let omega = 1 / pow(10000.0, Double(k) / (Double(dim) / 2))
                values[p * dim + k] = Float(sin(Double(p) * omega))
                values[p * dim + dim / 2 + k] = Float(cos(Double(p) * omega))
            }
        }
        return MLXArray(values, [1, positions, dim])
    }

    /// ImageNet-normalised, padded frames `[N, Hp, Wp, 3]` -> features `[N, Hp/8, Wp/8, 2*dim]`, in chunks of `chunk`.
    public func features(_ frames: MLXArray, chunk: Int = 8, checkpoint: () throws -> Void = {}) rethrows -> MLXArray {
        var parts: [MLXArray] = []
        for start in stride(from: 0, to: frames.dim(0), by: chunk) {
            try checkpoint()
            let f = dotConv(encoder(frames[start..<Swift.min(start + chunk, frames.dim(0))]))
            eval(f)
            parts.append(f)
        }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
    }

    /// Window starts of `forward` (stride S/2, the last window ending at or after T) and the padded length.
    public static func windows(frames t: Int, window s: Int) -> (starts: [Int], padded: Int) {
        guard t > 2 else { return ([0], t) }
        var starts: [Int] = [], start = 0
        while start + s < t { starts.append(start); start += s / 2 }
        starts.append(start)
        return (starts, Swift.max(t, start + s))
    }

    /// Spatial replicate padding of `InputPadder` (sintel mode): to multiples of 64, centred.
    public static func padding(height: Int, width: Int) -> (top: Int, bottom: Int, left: Int, right: Int) {
        let ph = (((height / 64) + 1) * 64 - height) % 64, pw = (((width / 64) + 1) * 64 - width) % 64
        return (ph / 2, ph - ph / 2, pw / 2, pw - pw / 2)
    }

    /// Frames `[T, H, W, 3]` in 0...255 (T >= 3) -> tracks of every frame-0 pixel. `iters` refinement steps per window.
    public func track(_ images: MLXArray, iters: Int = 4, trace: AllTrackerTrace? = nil, checkpoint: () throws -> Void = {}) throws -> AllTrackerOutput {
        let t = images.dim(0), h = images.dim(1), w = images.dim(2), s = config.window
        precondition(t >= 3, "AllTracker multi-frame tracking needs at least 3 frames")
        let (starts, tp) = Self.windows(frames: t, window: s)
        let mean = MLXArray([Float(0.485), 0.456, 0.406]), std = MLXArray([Float(0.229), 0.224, 0.225])
        var x = ((images.asType(.float32) / 255) - mean) / std
        if tp > t { x = concatenated([x, broadcast(x[(t - 1)..<t], to: [tp - t, h, w, 3])], axis: 0) }
        let pad = Self.padding(height: h, width: w)
        if pad.top + pad.bottom + pad.left + pad.right > 0 {
            x = padded(x, widths: [0, .init((pad.top, pad.bottom)), .init((pad.left, pad.right)), 0], mode: .edge)
        }
        let hp = h + pad.top + pad.bottom, wp = w + pad.left + pad.right, h8 = hp / 8, w8 = wp / 8
        let fmaps = try features(x.asType(.float16), checkpoint: checkpoint)
        trace?.fmaps = fmaps

        var fullFlows8 = MLXArray.zeros([tp, h8, w8, 2], type: Float.self)
        var fullVisconfs8 = MLXArray.zeros([tp, h8, w8, 2], type: Float.self)
        var flowsOut = MLXArray.zeros([tp, h, w, 2], type: Float.self)
        var visOut = MLXArray.zeros([tp, h, w, 2], type: Float.self)
        var visits = [Int](repeating: 0, count: tp)
        let anchor = fmaps[0]
        for start in starts {
            try checkpoint()
            let range = start..<(start + s)
            let result = try window(
                anchor: anchor, fmaps2: fmaps[range], flows8: fullFlows8[range], visconfs8: fullVisconfs8[range], iters: iters, trace: trace, checkpoint: checkpoint)
            trace?.flows8.append(result.flows8)
            trace?.visconfs8.append(result.visconfs8)
            let flowUp = result.flowUp[0..., pad.top..<(pad.top + h), pad.left..<(pad.left + w), 0...]
            let visUp = sigmoid(result.visconfUp[0..., pad.top..<(pad.top + h), pad.left..<(pad.left + w), 0...])
            flowsOut = concatenated([flowsOut[..<start], flowUp, flowsOut[(start + s)...]], axis: 0)
            visOut = concatenated([visOut[..<start], visUp, visOut[(start + s)...]], axis: 0)
            fullFlows8 = concatenated([fullFlows8[..<start], result.flows8, fullFlows8[(start + s)...]], axis: 0)
            fullVisconfs8 = concatenated([fullVisconfs8[..<start], result.visconfs8, fullVisconfs8[(start + s)...]], axis: 0)
            for i in range { visits[i] += 1 }
            // Frames no window has reached yet start from their nearest visited frame (the lower one on a tie).
            let visited = visits.indices.filter { visits[$0] > 0 }
            var source = Array(0..<tp)
            for i in visits.indices where visits[i] == 0 {
                source[i] = visited.min { abs($0 - i) < abs($1 - i) || (abs($0 - i) == abs($1 - i) && $0 < $1) }!
            }
            if source != Array(0..<tp) {
                let index = MLXArray(source.map(Int32.init))
                fullFlows8 = fullFlows8.take(index, axis: 0)
                fullVisconfs8 = fullVisconfs8.take(index, axis: 0)
            }
            eval(flowsOut, visOut, fullFlows8, fullVisconfs8)
        }
        var flows = flowsOut[..<t]
        flows = concatenated([MLXArray.zeros([1, h, w, 2], type: Float.self), flows[1...]], axis: 0)
        let xs = broadcast(MLXArray(0..<w).asType(.float32).reshaped([1, 1, w]), to: [1, h, w])
        let ys = broadcast(MLXArray(0..<h).asType(.float32).reshaped([1, h, 1]), to: [1, h, w])
        let grid = stacked([xs, ys], axis: -1)
        let vis = visOut[..<t]
        let out = AllTrackerOutput(tracks: flows + grid, visibility: vis[.ellipsis, 0], confidence: vis[.ellipsis, 1])
        eval(out.tracks, out.visibility, out.confidence)
        return out
    }

    struct WindowResult { let flows8, visconfs8, flowUp, visconfUp: MLXArray }

    /// `forward_window`: one window of S frames against the anchor; flows and logits stay float32.
    func window(
        anchor: MLXArray, fmaps2: MLXArray, flows8 initialFlows: MLXArray, visconfs8 initialVis: MLXArray, iters: Int, trace: AllTrackerTrace?, checkpoint: () throws -> Void
    ) throws -> WindowResult {
        let s = fmaps2.dim(0), h8 = fmaps2.dim(1), w8 = fmaps2.dim(2), d = config.dim
        let corr = AllTrackerCorrelation(anchor: anchor, targets: fmaps2, levels: config.corrLevels, radius: config.corrRadius)
        var flowfeat = broadcast(anchor[.newAxis, .ellipsis, ..<d], to: [s, h8, w8, d])
        let ctx = broadcast(anchor[.newAxis, .ellipsis, d...], to: [s, h8, w8, d]) + timeEmb[0].asType(.float16).reshaped([s, 1, 1, d])
        let xs = broadcast(MLXArray(0..<w8).asType(.float32).reshaped([1, 1, w8]), to: [s, h8, w8])
        let ys = broadcast(MLXArray(0..<h8).asType(.float32).reshaped([1, h8, 1]), to: [s, h8, w8])
        let coords1 = stacked([xs, ys], axis: -1)
        var flows8 = initialFlows, visconfs8 = initialVis
        var mask = MLXArray.zeros([1], type: Float.self)
        for _ in 0..<iters {
            try checkpoint()
            let c = corr.lookup(coords1 + flows8).asType(.float16)
            if trace?.corr0 == nil { trace?.corr0 = c }
            flowfeat = updateBlock(flowfeat: flowfeat, ctxfeat: ctx, visconf: visconfs8.asType(.float16), corr: c, flow: flows8.asType(.float16), frames: s)
            if trace?.flowfeat0 == nil { trace?.flowfeat0 = flowfeat }
            // swiftlint:disable:next shorthand_operator
            flows8 = flows8 + flowHead(flowfeat).asType(.float32)
            // swiftlint:disable:next shorthand_operator
            visconfs8 = visconfs8 + visconfHead(flowfeat).asType(.float32)
            mask = 0.25 * upsampleWeight(flowfeat).asType(.float32)
            eval(flowfeat, flows8, visconfs8, mask)
        }
        return WindowResult(flows8: flows8, visconfs8: visconfs8, flowUp: Self.upsample(flows8, mask: mask), visconfUp: Self.upsample(visconfs8, mask: mask))
    }

    /// `upsample_data`: convex combination of the 3x3 neighbourhood of `8 * x` (zero padded), weights softmaxed over the 9.
    /// `x`: `[N, h, w, C]`, `mask`: `[N, h, w, 576]` -> `[N, 8h, 8w, C]`, float32.
    static func upsample(_ x: MLXArray, mask: MLXArray) -> MLXArray {
        let n = x.dim(0), h = x.dim(1), w = x.dim(2), c = x.dim(3)
        let weights = softmax(mask.asType(.float32).reshaped([n, h, w, 9, 64]), axis: 3).transposed(0, 1, 2, 4, 3) // [n,h,w,64,9]
        let p = padded(8 * x.asType(.float32), widths: [0, 1, 1, 0])
        var patches: [MLXArray] = []
        for ky in 0..<3 { for kx in 0..<3 { patches.append(p[0..., ky..<(ky + h), kx..<(kx + w), 0...]) } }
        let neighbourhood = stacked(patches, axis: 3) // [n,h,w,9,c]
        let up = matmul(weights, neighbourhood).reshaped([n, h, w, 8, 8, c])
        return up.transposed(0, 1, 3, 2, 4, 5).reshaped([n, 8 * h, 8 * w, c])
    }
}
