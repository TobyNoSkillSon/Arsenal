// SPDX-License-Identifier: Apache-2.0. MLX-Swift port of kopperx/RelayVSR @ e8567733 (see PORTED-FROM.md).
// The per-frame decoder: RelayVSR's `FlashVSRConditionNet` variant S (`refvsr_inference/models/flash/model.py`) in
// endpoint mode. Each Wan keyframe latent is primed once into per-layer condition K/V (`prepare`); a window between
// two keyframes decodes every LR frame against both endpoints plus a rolling history of `window − 1` frames, with
// query-centred, truncated spatial windows per K/V plane (`_local_attention.py`, exact via `WindowPlan`).
// Parameter paths follow the checkpoint; `condition_rgb_projection` (a training-only head) is not loaded.
import Foundation
import MLX
import MLXFast
import MLXNN

public struct FlashConfig: Sendable {
    public var dim = 512, depth = 10, heads = 8, kvGroups = 2, conditionChannels = 48
    public var encoderChannels = [64, 128, 128], hidden = 1408, spatialHead = 1024, history = 2
    public var videoWindow = 24, conditionWindow = 48, conditionSelfWindow = 48
    public var eps: Float = 1e-5
    public var headDim: Int { dim / heads }
    public init() {}
    public static func tiny() -> FlashConfig {
        var c = FlashConfig()
        c.dim = 64; c.depth = 1; c.heads = 1; c.kvGroups = 1; c.encoderChannels = [8, 8, 8]; c.hidden = 64; c.spatialHead = 32
        c.videoWindow = 4; c.conditionWindow = 4; c.conditionSelfWindow = 4
        return c
    }
}

final class FlashAttention: Module {
    @ModuleInfo var query: Linear
    @ModuleInfo var key: Linear
    @ModuleInfo var value: Linear
    @ModuleInfo(key: "condition_key") var conditionKey: Linear
    @ModuleInfo(key: "condition_value") var conditionValue: Linear
    @ModuleInfo(key: "key_norm") var keyNorm: RMSNormLayer
    @ModuleInfo(key: "value_norm") var valueNorm: RMSNormLayer
    @ModuleInfo var output: Linear
    init(_ c: FlashConfig) {
        let kv = c.kvGroups * c.headDim
        _query.wrappedValue = Linear(c.dim, c.dim); _key.wrappedValue = Linear(c.dim, kv); _value.wrappedValue = Linear(c.dim, kv)
        _conditionKey.wrappedValue = Linear(c.dim, kv); _conditionValue.wrappedValue = Linear(c.dim, kv)
        _keyNorm.wrappedValue = RMSNormLayer(c.headDim, eps: c.eps); _valueNorm.wrappedValue = RMSNormLayer(c.headDim, eps: c.eps)
        _output.wrappedValue = Linear(c.dim, c.dim)
    }
}

final class SwiGLU: Module {
    @ModuleInfo(key: "gate_up_proj") var gateUp: Linear
    @ModuleInfo var down: Linear
    init(_ dim: Int, _ hidden: Int) {
        _gateUp.wrappedValue = Linear(dim, 2 * hidden, bias: false); _down.wrappedValue = Linear(hidden, dim, bias: false)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let gu = gateUp(x), half = gu.dim(-1) / 2
        return down(silu(gu[.ellipsis, 0..<half]) * gu[.ellipsis, half...])
    }
}

final class FlashBlock: Module {
    @ModuleInfo(key: "attention_norm") var attentionNorm: RMSNormLayer
    @ModuleInfo var attention: FlashAttention
    @ModuleInfo(key: "feed_forward_norm") var feedForwardNorm: RMSNormLayer
    @ModuleInfo(key: "feed_forward") var feedForward: SwiGLU
    init(_ c: FlashConfig) {
        _attentionNorm.wrappedValue = RMSNormLayer(c.dim, eps: c.eps); _attention.wrappedValue = FlashAttention(c)
        _feedForwardNorm.wrappedValue = RMSNormLayer(c.dim, eps: c.eps); _feedForward.wrappedValue = SwiGLU(c.dim, c.hidden)
    }
}

final class FlashBackbone: Module {
    @ModuleInfo var blocks: [FlashBlock]
    init(_ c: FlashConfig) { _blocks.wrappedValue = (0..<c.depth).map { _ in FlashBlock(c) } }
}

final class FlashLREncoder: Module {
    @ModuleInfo var layers: [UnaryLayer]
    @ModuleInfo var norm: RMSNormLayer
    init(_ c: FlashConfig) {
        var l: [UnaryLayer] = []
        var inC = 3
        for (outC, stride) in zip(c.encoderChannels, [2, 2, 1]) {
            l += [Conv2d(inputChannels: inC, outputChannels: outC, kernelSize: 3, stride: .init((stride, stride)), padding: 1), SiLU()]
            inC = outC
        }
        l.append(Conv2d(inputChannels: inC, outputChannels: c.dim, kernelSize: 1))
        _layers.wrappedValue = l
        _norm.wrappedValue = RMSNormLayer(c.dim, eps: c.eps)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = layers.reduce(x) { $1($0) }
        return norm(y.reshaped([y.dim(0), -1, y.dim(3)]))
    }
}

final class FlashConditionEncoder: Module {
    @ModuleInfo var projection: Conv2d
    @ModuleInfo var norm: RMSNormLayer
    init(_ c: FlashConfig) {
        _projection.wrappedValue = Conv2d(inputChannels: c.conditionChannels, outputChannels: c.dim, kernelSize: 1)
        _norm.wrappedValue = RMSNormLayer(c.dim, eps: c.eps)
    }
}

/// One keyframe's primed per-layer condition K/V (normalised, unrotated), [1, kvGroups, N, headDim] each.
public struct FlashCondition {
    public let keys: [MLXArray], values: [MLXArray]
    public let height: Int, width: Int
}

/// The decoder state inside one window between two keyframes.
public final class FlashWindowState {
    let start: FlashCondition, end: FlashCondition
    var historyK: [MLXArray?], historyV: [MLXArray?]
    public private(set) var frame = 0
    init(start: FlashCondition, end: FlashCondition, depth: Int) {
        self.start = start; self.end = end
        historyK = .init(repeating: nil, count: depth); historyV = historyK
    }
}

public final class FlashDecoder: Module {
    public let config: FlashConfig
    @ModuleInfo(key: "lr_encoder") var lrEncoder: FlashLREncoder
    @ModuleInfo(key: "condition_encoder") var conditionEncoder: FlashConditionEncoder
    @ParameterInfo(key: "video_type_embedding") var videoType: MLXArray
    @ParameterInfo(key: "condition_type_embedding") var conditionType: MLXArray
    @ModuleInfo var backbone: FlashBackbone
    @ModuleInfo(key: "spatial_head") var spatialHead: [UnaryLayer]
    @ModuleInfo(key: "residual_projection") var residualProjection: Linear
    private var plans: [String: WindowPlan] = [:]
    private var ropes: [String: (MLXArray, MLXArray)] = [:]
    private var resize: [String: (MLXArray, MLXArray)] = [:]

    public init(_ c: FlashConfig = FlashConfig()) {
        config = c
        _lrEncoder.wrappedValue = FlashLREncoder(c); _conditionEncoder.wrappedValue = FlashConditionEncoder(c)
        _videoType.wrappedValue = MLXArray.zeros([1, 1, c.dim]); _conditionType.wrappedValue = MLXArray.zeros([1, 1, c.dim])
        _backbone.wrappedValue = FlashBackbone(c); _spatialHead.wrappedValue = [Linear(c.dim, c.spatialHead), SiLU()]
        _residualProjection.wrappedValue = Linear(c.spatialHead, 3 * 16 * 16)
    }

    var dtype: DType { residualProjection.weight.dtype }

    private func plan(_ h: Int, _ w: Int, _ windows: [Int]) -> WindowPlan {
        let key = "\(h)x\(w):" + windows.map(String.init).joined(separator: ",")
        if let p = plans[key] { return p }
        let p = WindowPlan(height: h, width: w, planes: windows.map { SpatialWindow($0, $0, .centred) })
        plans[key] = p
        return p
    }

    /// RoPE (temporal 16 | height 24 | width 24) in the compute dtype, as the maker rounds its tables.
    private func rope(_ t: Int, _ h: Int, _ w: Int) -> (MLXArray, MLXArray) {
        let key = "\(t):\(h)x\(w)"
        if let r = ropes[key] { return r }
        let r = Rope.tables(positions: Rope.grid(t: t, height: h, width: w), dims: (16, 24, 24), dtype: dtype)
        ropes[key] = r
        return r
    }

    private func heads(_ x: MLXArray, _ count: Int) -> MLXArray {
        x.reshaped([1, x.dim(1), count, config.headDim]).transposed(0, 2, 1, 3)
    }

    private func attend(_ block: FlashBlock, _ x: MLXArray, q: MLXArray, keys: [MLXArray], values: [MLXArray], plan: WindowPlan) -> MLXArray {
        let o = plan.attend(q, keys: keys, values: values, scale: 1 / Float(config.headDim).squareRoot())
        return block.attention.output(o.transposed(0, 2, 1, 3).reshaped([1, x.dim(1), config.dim]))
    }

    /// Prime one keyframe latent (1, H/4, W/4, 48) into per-layer condition K/V (`prepare_condition`).
    public func prepare(latent: MLXArray) -> FlashCondition {
        let (h, w) = (latent.dim(1), latent.dim(2)), c = config
        var x = conditionEncoder.norm(conditionEncoder.projection(latent.asType(dtype)).reshaped([1, h * w, c.dim])) + conditionType
        let (cs, sn) = rope(0, h, w), p = plan(h, w, [c.conditionSelfWindow])
        var keys: [MLXArray] = [], values: [MLXArray] = []
        for block in backbone.blocks {
            let a = block.attention, nx = block.attentionNorm(x)
            let q = heads(a.query(nx), c.heads)
            let k = a.keyNorm(heads(a.conditionKey(nx), c.kvGroups)), v = a.valueNorm(heads(a.conditionValue(nx), c.kvGroups))
            keys.append(k); values.append(v)
            // swiftlint:disable:next shorthand_operator
            x = x + attend(block, x, q: Rope.apply(q, cos: cs, sin: sn), keys: [Rope.apply(k, cos: cs, sin: sn)], values: [v], plan: p)
            // swiftlint:disable:next shorthand_operator
            x = x + block.feedForward(block.feedForwardNorm(x))
        }
        return FlashCondition(keys: keys, values: values, height: h, width: w)
    }

    public func begin(start: FlashCondition, end: FlashCondition) -> FlashWindowState {
        FlashWindowState(start: start, end: end, depth: config.depth)
    }

    /// Decode one LR frame (1, H, W, 3) in [−1, 1], H and W multiples of 4 → (1, 4H, 4W, 3) in [−1, 1].
    public func decode(_ lr: MLXArray, state: FlashWindowState, taps: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        let c = config, (hh, ww) = (lr.dim(1), lr.dim(2)), (h, w) = (hh / 4, ww / 4), n = h * w
        precondition(state.start.height == h && state.start.width == w, "condition and LR grids differ")
        let lrx = lr.asType(dtype)
        var x = lrEncoder(lrx)
        taps?("lr_encoder", x)
        // swiftlint:disable:next shorthand_operator
        x = x + videoType
        let previous = state.historyK[0] == nil ? 0 : state.historyK[0]!.dim(2) / n
        let (qc, qs) = rope(0, h, w)
        var kRopeC: [MLXArray] = [], kRopeS: [MLXArray] = []
        for t in [0, 0] + Array(-previous...0) { let r = rope(t, h, w); kRopeC.append(r.0); kRopeS.append(r.1) }
        let kc = concatenated(kRopeC, axis: 0), ks = concatenated(kRopeS, axis: 0)
        let p = plan(h, w, [c.conditionWindow, c.conditionWindow] + Array(repeating: c.videoWindow, count: previous + 1))
        for (index, block) in backbone.blocks.enumerated() {
            let a = block.attention, nx = block.attentionNorm(x)
            let q = heads(a.query(nx), c.heads)
            let k = a.keyNorm(heads(a.key(nx), c.kvGroups)), v = a.valueNorm(heads(a.value(nx), c.kvGroups))
            let videoK = state.historyK[index].map { concatenated([$0, k], axis: 2) } ?? k
            let videoV = state.historyV[index].map { concatenated([$0, v], axis: 2) } ?? v
            // Keep the last `history − 1` frames for the next step (`_trim_video_cache`).
            let keep = (c.history - 1) * n
            state.historyK[index] = keep == 0 ? nil : videoK[0..., 0..., (videoK.dim(2) - keep)...]
            state.historyV[index] = keep == 0 ? nil : videoV[0..., 0..., (videoV.dim(2) - keep)...]
            let allK = Rope.apply(concatenated([state.start.keys[index], state.end.keys[index], videoK], axis: 2), cos: kc, sin: ks)
            let allV = concatenated([state.start.values[index], state.end.values[index], videoV], axis: 2)
            let planes = 2 + previous + 1
            let pk = (0..<planes).map { allK[0..., 0..., ($0 * n)..<(($0 + 1) * n)] }
            let pv = (0..<planes).map { allV[0..., 0..., ($0 * n)..<(($0 + 1) * n)] }
            // swiftlint:disable:next shorthand_operator
            x = x + attend(block, x, q: Rope.apply(q, cos: qc, sin: qs), keys: pk, values: pv, plan: p)
            // swiftlint:disable:next shorthand_operator
            x = x + block.feedForward(block.feedForwardNorm(x))
        }
        state.advance()
        // Reconstruct: bicubic 4× of the LR frame plus a pixel-shuffled (×16) residual from the tokens.
        let head = spatialHead.reduce(x) { $1($0) }
        let residual = residualProjection(head).reshaped([1, h, w, 3, 16, 16]).transposed(0, 1, 4, 2, 5, 3).reshaped([1, hh * 4, ww * 4, 3])
        let key = "\(hh)x\(ww)"
        if resize[key] == nil { resize[key] = (RelayVSRResize.bicubic(inN: hh, scale: 4), RelayVSRResize.bicubic(inN: ww, scale: 4)) }
        let (my, mx) = resize[key]!
        let bicubic = RelayVSRResize.apply(lrx[0], y: my, x: mx).expandedDimensions(axis: 0)
        return bicubic + residual
    }
}

extension FlashWindowState {
    func advance() { frame += 1 }
}
