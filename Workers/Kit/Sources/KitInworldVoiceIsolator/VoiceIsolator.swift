// SPDX-License-Identifier: MIT
// Inworld Voice Isolator v1, offline checkpoint (inworld/voice-isolator, denoiser.safetensors; Apache-2.0), ported to MLX
// from the maker's inference package inworld-voice-isolation 1.0.0 (github.com/inworld-ai/voice-isolator @ c73b3fa):
// src/inworld/voice_isolation/model.py (VoiceIsolatorNetwork and its modules) and scan.py (selective_scan; the Metal
// kernel below is the maker's own mps kernel, rewritten for MLXFast.metalKernel). Only the two-sided offline network is
// ported: no streaming, no look-ahead, no dual mode. A band-split dual-path network over the 48 kHz STFT (n_fft 2048,
// hop 480): 46 band tokens of 512, seven blocks alternating time/band attention and bidirectional Mamba along time and
// across bands, per-band heads that predict a bounded complex mask and residual per bin.
import Foundation
import MLX
import MLXFast
import MLXFFT
import MLXNN

struct IsolatorConfig {
    let width: Int, heads: Int, nFFT: Int, hop: Int, sampleRate: Int
    let blockTypes: [String]
    let bandPlan: [(Int, Int)]
    let correctionBound: Float
    let chunkSeconds: Double, overlapSeconds: Double
    let mambaState: Int, mambaConv: Int, mambaExpand: Int
    let exclusiveTime: Bool, exclusiveBand: Bool

    /// The architecture JSON the release stores in the safetensors metadata under "config". A checkpoint this port does
    /// not implement (causal, look-ahead, dual mode, FiLM, extra passes) is refused rather than guessed.
    init(_ raw: [String: Any]) throws {
        func int(_ k: String, _ d: Int) -> Int { (raw[k] as? NSNumber)?.intValue ?? d }
        func dbl(_ k: String, _ d: Double) -> Double { (raw[k] as? NSNumber)?.doubleValue ?? d }
        func flag(_ k: String) -> Bool { (raw[k] as? NSNumber)?.boolValue ?? false }
        if flag("causal") || flag("dual_mode") || flag("mode_film") || int("lookahead_frames", 0) != 0
            || !((raw["lookahead_frames_choices"] as? [Any]) ?? []).isEmpty || int("offline_passes", 1) != 1
            || int("attention_window_frames", 0) != 0
        {
            throw RunnerError.failed("This port runs only the offline (two-sided, one-pass) Voice Isolator checkpoint.")
        }
        for (k, v) in [("representation", "bands"), ("decoder_type", "complex_mask_residual")] {
            if let given = raw[k] as? String, given != v { throw RunnerError.failed("Unsupported \(k)=\(given).") }
        }
        width = int("width", 320); heads = int("num_heads", 8); nFFT = int("n_fft", 2048); hop = int("hop_length", 480)
        sampleRate = int("sample_rate", 48000)
        blockTypes = (raw["block_types"] as? [String]) ?? ["transformer", "mamba", "transformer", "mamba", "transformer", "mamba", "transformer"]
        if let plan = raw["band_plan"] as? [[NSNumber]] {
            bandPlan = plan.map { ($0[0].intValue, $0[1].intValue) }
        } else {
            bandPlan = [(100, 1000), (250, 4000), (500, 8000), (1000, 16000), (2000, 24000)]
        }
        correctionBound = Float(dbl("correction_bound", 0.5))
        chunkSeconds = dbl("chunk_seconds", 12); overlapSeconds = dbl("overlap_seconds", 2)
        mambaState = int("mamba_state", 16); mambaConv = int("mamba_conv", 4); mambaExpand = int("mamba_expand", 2)
        let exclusive = (raw["exclusive_self_attention"] as? NSNumber)?.boolValue ?? true
        let axes = raw["exclusive_axes"] as? String ?? "time"
        exclusiveTime = exclusive && (axes == "both" || axes == "time")
        exclusiveBand = exclusive && (axes == "both" || axes == "band")
        guard mambaState <= 16 else { throw RunnerError.failed("mamba_state above 16 is not supported by the scan kernel.") }
    }

    /// model.py band_edges: bin ranges [start, end) covering every bin once.
    var edges: [(Int, Int)] {
        let bins = nFFT / 2 + 1
        let hzPerBin = Double(sampleRate) / Double(nFFT)
        var out: [(Int, Int)] = []
        var start = 0
        for (widthHz, uptoHz) in bandPlan {
            let w = Swift.max(1, Int((Double(widthHz) / hzPerBin).rounded(.toNearestOrEven)))
            let upto = Swift.min(bins, Int((Double(uptoHz) / hzPerBin).rounded(.toNearestOrEven)))
            while start < upto {
                let end = Swift.min(start + w, upto)
                out.append((start, end)); start = end
            }
        }
        if start < bins { out.append((start, bins)) }
        return out
    }
}

// MARK: - Modules (property keys follow the checkpoint; numbered Sequential children are renamed in `checkpointKey`)

final class BandEncoder: Module {
    @ModuleInfo var norm: LayerNorm
    @ModuleInfo var linear: Linear
    init(_ inDim: Int, _ width: Int) {
        _norm.wrappedValue = LayerNorm(dimensions: inDim, eps: 1e-5)
        _linear.wrappedValue = Linear(inDim, width)
    }
    /// The LayerNorm runs in float32 (a bin can reach about 1,000 times the input's peak), then the Linear in `x`'s dtype.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let normed = MLXFast.layerNorm(x.asType(.float32), weight: norm.weight!.asType(.float32), bias: norm.bias!.asType(.float32), eps: 1e-5)
        return linear(normed.asType(x.dtype))
    }
}

/// model.py rope_tables / apply_rope: half-split rotary positions, base 10000, angles in float32.
func ropeTables(frames: Int, headDim: Int, dtype: DType) -> (MLXArray, MLXArray) {
    let half = headDim / 2
    let inv = MLX.pow(MLXArray(Float(10000)), -MLXArray(0..<half).asType(.float32) / Float(half))
    let angles = MLXArray(0..<frames).asType(.float32).expandedDimensions(axis: 1) * inv.expandedDimensions(axis: 0)
    return (MLX.cos(angles).asType(dtype), MLX.sin(angles).asType(dtype))
}

func applyRope(_ x: MLXArray, _ cos: MLXArray, _ sin: MLXArray) -> MLXArray {
    let half = x.dim(-1) / 2
    let x1 = x[.ellipsis, ..<half], x2 = x[.ellipsis, half...]
    return concatenated([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis: -1)
}

/// model.py exclusive: removes each token's component along its own value, in float32.
func exclusive(_ output: MLXArray, _ value: MLXArray) -> MLXArray {
    let o = output.asType(.float32), v = value.asType(.float32)
    let coefficient = (o * v).sum(axis: -1, keepDims: true) / MLX.maximum((v * v).sum(axis: -1, keepDims: true), MLXArray(Float(1e-6)))
    return (o - coefficient * v).asType(output.dtype)
}

final class TimeAttention: Module {
    let heads: Int, headDim: Int, useExclusive: Bool
    @ModuleInfo var qkv: Linear
    @ModuleInfo var proj: Linear
    init(_ width: Int, _ heads: Int, _ useExclusive: Bool) {
        self.heads = heads; headDim = width / heads; self.useExclusive = useExclusive
        _qkv.wrappedValue = Linear(width, 3 * width); _proj.wrappedValue = Linear(width, width)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), t = x.dim(1), w = x.dim(2)
        let qkv = qkv(x).reshaped([b, t, 3, heads, headDim]).transposed(2, 0, 3, 1, 4)
        var q = qkv[0], k = qkv[1]
        let v = qkv[2]
        let (cos, sin) = ropeTables(frames: t, headDim: headDim, dtype: q.dtype)
        q = applyRope(q, cos, sin); k = applyRope(k, cos, sin)
        var out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(headDim).squareRoot(), mask: nil)
        if useExclusive { out = exclusive(out, v) }
        return proj(out.transposed(0, 2, 1, 3).reshaped([b, t, w]))
    }
}

final class TimeBlock: Module {
    @ModuleInfo var norm1: LayerNorm
    @ModuleInfo var attn: TimeAttention
    @ModuleInfo var norm2: LayerNorm
    @ModuleInfo(key: "ffn_in") var ffnIn: Linear
    @ModuleInfo(key: "ffn_out") var ffnOut: Linear
    init(_ c: IsolatorConfig) {
        _norm1.wrappedValue = LayerNorm(dimensions: c.width, eps: 1e-5)
        _attn.wrappedValue = TimeAttention(c.width, c.heads, c.exclusiveTime)
        _norm2.wrappedValue = LayerNorm(dimensions: c.width, eps: 1e-5)
        _ffnIn.wrappedValue = Linear(c.width, 4 * c.width); _ffnOut.wrappedValue = Linear(4 * c.width, c.width)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x + attn(norm1(x))
        return h + ffnOut(gelu(ffnIn(norm2(h))))
    }
}

/// torch.nn.MultiheadAttention's stored weights; the maker calls scaled_dot_product_attention on them directly.
final class PackedAttention: Module {
    @ParameterInfo(key: "in_proj_weight") var inWeight: MLXArray
    @ParameterInfo(key: "in_proj_bias") var inBias: MLXArray
    @ModuleInfo(key: "out_proj") var outProj: Linear
    init(_ width: Int) {
        _inWeight.wrappedValue = MLXArray.zeros([3 * width, width]); _inBias.wrappedValue = MLXArray.zeros([3 * width])
        _outProj.wrappedValue = Linear(width, width)
    }
}

final class BandTransformer: Module {
    let heads: Int, useExclusive: Bool
    @ModuleInfo(key: "self_attn") var selfAttn: PackedAttention
    @ModuleInfo var linear1: Linear
    @ModuleInfo var linear2: Linear
    @ModuleInfo var norm1: LayerNorm
    @ModuleInfo var norm2: LayerNorm
    init(_ c: IsolatorConfig) {
        heads = c.heads; useExclusive = c.exclusiveBand
        _selfAttn.wrappedValue = PackedAttention(c.width)
        _linear1.wrappedValue = Linear(c.width, 4 * c.width); _linear2.wrappedValue = Linear(4 * c.width, c.width)
        _norm1.wrappedValue = LayerNorm(dimensions: c.width, eps: 1e-5); _norm2.wrappedValue = LayerNorm(dimensions: c.width, eps: 1e-5)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), n = x.dim(1), w = x.dim(2), hd = w / heads
        let qkv = (matmul(norm1(x), selfAttn.inWeight.T) + selfAttn.inBias).reshaped([b, n, 3, heads, hd]).transposed(2, 0, 3, 1, 4)
        let v = qkv[2]
        var out = MLXFast.scaledDotProductAttention(queries: qkv[0], keys: qkv[1], values: v, scale: 1 / Float(hd).squareRoot(), mask: nil)
        if useExclusive { out = exclusive(out, v) }
        let h = x + selfAttn.outProj(out.transposed(0, 2, 1, 3).reshaped([b, n, w]))
        return h + linear2(gelu(linear1(norm2(h))))
    }
}

final class DualPathAttention: Module {
    @ModuleInfo(key: "time_transformer") var time: TimeBlock
    @ModuleInfo(key: "band_transformer") var band: BandTransformer
    init(_ c: IsolatorConfig) {
        _time.wrappedValue = TimeBlock(c); _band.wrappedValue = BandTransformer(c)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), n = x.dim(1), t = x.dim(2), w = x.dim(3)
        var h = time(x.reshaped([b * n, t, w]))
        h = h.reshaped([b, n, t, w]).transposed(0, 2, 1, 3).reshaped([b * t, n, w])
        h = band(h)
        return h.reshaped([b, t, n, w]).transposed(0, 2, 1, 3)
    }
}

/// Depthwise Conv1d [channels, 1, k] with padding k - 1, of which the maker keeps the first `frames` outputs (causal).
final class DepthwiseConv: Module {
    var weight: MLXArray
    var bias: MLXArray
    init(_ channels: Int, _ kernel: Int) {
        weight = MLXArray.zeros([channels, 1, kernel]); bias = MLXArray.zeros([channels])
    }
    /// x [B, T, C] -> [B, T, C]
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let k = weight.dim(2), t = x.dim(1)
        let w = weight[0..., 0, 0...].asType(x.dtype)  // [C, k]
        let padded = MLX.padded(x, widths: [[0, 0], [k - 1, 0], [0, 0]])
        var out = padded[0..., 0..<t, 0...] * w[0..., 0]
        for j in 1..<k { out = out + padded[0..., j..<(j + t), 0...] * w[0..., j] }
        return out + bias.asType(x.dtype)
    }
}

/// scan.py's Metal kernel for Apple GPUs: each thread keeps one (row, channel) state in registers and walks the frames,
/// in float32. y_t = c_t . h_t + d u_t, h_t = exp(delta_t a) h_{t-1} + delta_t b_t u_t, times silu(z_t).
let selectiveScanKernel = MLXFast.metalKernel(
    name: "inworld_selective_scan",
    inputNames: ["u", "delta", "a", "b", "c", "d", "z"],
    outputNames: ["y"],
    source: """
        uint index = thread_position_in_grid.x;
        const uint frames = u_shape[1];
        if (index >= u_shape[0] * CH) { return; }
        const uint row = index / CH;
        const uint channel = index % CH;
        float h[NS];
        float rate[NS];
        for (uint n = 0; n < NS; ++n) { rate[n] = a[channel * NS + n]; h[n] = 0.0f; }
        const float skip = d[channel];
        for (uint t = 0; t < frames; ++t) {
            const uint at = (row * frames + t) * CH + channel;
            const uint bt = (row * frames + t) * NS;
            const float step = delta[at];
            const float x = u[at];
            const float drive = step * x;
            float out = 0.0f;
            for (uint n = 0; n < NS; ++n) {
                h[n] = metal::precise::exp(step * rate[n]) * h[n] + drive * b[bt + n];
                out += h[n] * c[bt + n];
            }
            out += x * skip;
            const float g = z[at];
            out *= metal::precise::divide(g, 1.0f + metal::precise::exp(-g));
            y[at] = out;
        }
        """)

/// Whether the Metal scan runs (set false by `ScanSelfTest` when the kernel disagrees with the stock MLX scan).
nonisolated(unsafe) var useMetalScan = true
/// Lab diagnostics: print the value ranges inside each Mamba (ISOLATOR_DEBUG_RANGES=1).
let debugRanges = ProcessInfo.processInfo.environment["ISOLATOR_DEBUG_RANGES"] == "1"

func selectiveScan(u: MLXArray, delta: MLXArray, a: MLXArray, b: MLXArray, c: MLXArray, d: MLXArray, z: MLXArray) -> MLXArray {
    useMetalScan ? metalScan(u: u, delta: delta, a: a, b: b, c: c, d: d, z: z) : stockScan(u: u, delta: delta, a: a, b: b, c: c, d: d, z: z)
}

/// scan.py's plain recurrence in stock MLX ops (the fallback and the self-test's reference): blocks of 64 frames, the
/// per-frame factors prepared a block at a time, the state carried frame by frame, all in float32.
func stockScan(u: MLXArray, delta: MLXArray, a: MLXArray, b: MLXArray, c: MLXArray, d: MLXArray, z: MLXArray) -> MLXArray {
    let u = u.asType(.float32), delta = delta.asType(.float32), a = a.asType(.float32), b = b.asType(.float32), c = c.asType(.float32)
    let rows = u.dim(0), frames = u.dim(1), channels = u.dim(2), states = a.dim(1)
    var h = MLXArray.zeros([rows, channels, states])
    var outputs: [MLXArray] = []
    var start = 0
    while start < frames {
        let stop = Swift.min(start + 64, frames)
        let step = delta[0..., start..<stop]
        let decay = MLX.exp(step.expandedDimensions(axis: -1) * a)  // [rows, L, C, N]
        let driven = (step * u[0..., start..<stop]).expandedDimensions(axis: -1) * b[0..., start..<stop].expandedDimensions(axis: 2)
        let readout = c[0..., start..<stop].expandedDimensions(axis: 2)
        for t in 0..<(stop - start) {
            h = decay[0..., t] * h + driven[0..., t]
            outputs.append((h * readout[0..., t]).sum(axis: -1))
        }
        eval(h)
        start = stop
    }
    let y = stacked(outputs, axis: 1) + u * d.asType(.float32)
    let g = z.asType(.float32)
    return y * (g * sigmoid(g))
}

enum ScanSelfTest {
    /// The Metal scan against the stock scan on small fixed inputs; on any disagreement beyond float32 rounding the stock
    /// path is used for this process. Returns the max relative difference.
    @discardableResult static func run() -> Float {
        let rows = 3, frames = 37, channels = 40, states = 16
        func fixed(_ shape: [Int], _ scale: Float, _ offset: Float = 0) -> MLXArray {
            let n = shape.reduce(1, *)
            return MLXArray((0..<n).map { Float(Foundation.sin(Double($0) * 0.7311 + 0.3)) * scale + offset }, shape)
        }
        let u = fixed([rows, frames, channels], 1), delta = MLX.abs(fixed([rows, frames, channels], 0.2)) + 0.01
        let a = -MLX.abs(fixed([channels, states], 1)) - 0.1, b = fixed([rows, frames, states], 0.5), c = fixed([rows, frames, states], 0.5)
        let d = fixed([channels], 1), z = fixed([rows, frames, channels], 2)
        let reference = stockScan(u: u, delta: delta, a: a, b: b, c: c, d: d, z: z)
        let kernel = metalScan(u: u, delta: delta, a: a, b: b, c: c, d: d, z: z)
        let diff = (MLX.abs(kernel - reference).max() / MLX.maximum(MLX.abs(reference).max(), MLXArray(Float(1e-6)))).item(Float.self)
        useMetalScan = diff.isFinite && diff < 1e-4
        if !useMetalScan { FileHandle.standardError.write(Data("inworld-voice-isolator: Metal scan self-test failed (\(diff)); using the stock MLX scan\n".utf8)) }
        return diff
    }
}

func metalScan(u: MLXArray, delta: MLXArray, a: MLXArray, b: MLXArray, c: MLXArray, d: MLXArray, z: MLXArray) -> MLXArray {
    let rows = u.dim(0), frames = u.dim(1), channels = u.dim(2), states = a.dim(1)
    let total = rows * channels
    return selectiveScanKernel(
        [u.asType(.float32), delta.asType(.float32), a.asType(.float32), b.asType(.float32), c.asType(.float32),
         d.asType(.float32), z.asType(.float32)],
        template: [("CH", channels), ("NS", states)],
        grid: (total, 1, 1), threadGroup: (Swift.min(256, Swift.max(total, 1)), 1, 1),
        outputShapes: [[rows, frames, channels]], outputDTypes: [.float32])[0]
}

final class Mamba: Module {
    let state: Int, dtRank: Int
    @ModuleInfo(key: "in_proj") var inProj: Linear
    @ModuleInfo var conv1d: DepthwiseConv
    @ModuleInfo(key: "x_proj") var xProj: Linear
    @ModuleInfo(key: "dt_proj") var dtProj: Linear
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ParameterInfo(key: "D") var d: MLXArray
    @ModuleInfo(key: "out_proj") var outProj: Linear
    init(_ width: Int, _ state: Int, _ conv: Int, _ expand: Int) {
        let inner = expand * width
        self.state = state; dtRank = (width + 15) / 16
        _inProj.wrappedValue = Linear(width, 2 * inner, bias: false)
        _conv1d.wrappedValue = DepthwiseConv(inner, conv)
        _xProj.wrappedValue = Linear(inner, dtRank + 2 * state, bias: false)
        _dtProj.wrappedValue = Linear(dtRank, inner)
        _aLog.wrappedValue = MLXArray.zeros([inner, state]); _d.wrappedValue = MLXArray.ones([inner])
        _outProj.wrappedValue = Linear(inner, width, bias: false)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let xz = inProj(x)
        let parts = split(xz, parts: 2, axis: -1)
        let u = silu(conv1d(parts[0]))
        let dbc = xProj(u)
        let dt = dbc[.ellipsis, ..<dtRank]
        let bm = dbc[.ellipsis, dtRank..<(dtRank + state)], cm = dbc[.ellipsis, (dtRank + state)...]
        let delta = softplus(matmul(dt, dtProj.weight.T).asType(.float32) + dtProj.bias!.asType(.float32))
        let y = selectiveScan(u: u, delta: delta, a: -MLX.exp(aLog.asType(.float32)), b: bm, c: cm, d: d, z: parts[1])
        if debugRanges {
            let out = outProj(y.asType(xz.dtype))
            FileHandle.standardError.write(Data(("range xz \(MLX.abs(xz.asType(.float32)).max().item(Float.self)) u \(MLX.abs(u.asType(.float32)).max().item(Float.self)) dbc \(MLX.abs(dbc.asType(.float32)).max().item(Float.self)) "
                + "y \(MLX.abs(y).max().item(Float.self)) out \(MLX.abs(out.asType(.float32)).max().item(Float.self))\n").utf8))
        }
        // float16 cannot hold the scan output (|y| reaches 2.3e5 on real audio) or out_proj's result (5e4): the tail of a
        // float16 Mamba runs in float32 (BidirectionalMamba continues it to its LayerNorm).
        if xz.dtype == .float16 { return matmul(y, outProj.weight.asType(.float32).T) }
        return outProj(y.asType(xz.dtype))
    }
}

final class BidirectionalMamba: Module {
    @ModuleInfo(key: "forward_blocks") var forwardBlocks: Mamba
    @ModuleInfo(key: "backward_blocks") var backwardBlocks: Mamba
    @ModuleInfo(key: "output_proj") var outputProj: Linear
    @ModuleInfo var norm: LayerNorm
    init(_ c: IsolatorConfig) {
        _forwardBlocks.wrappedValue = Mamba(c.width, c.mambaState, c.mambaConv, c.mambaExpand)
        _backwardBlocks.wrappedValue = Mamba(c.width, c.mambaState, c.mambaConv, c.mambaExpand)
        _outputProj.wrappedValue = Linear(2 * c.width, c.width)
        _norm.wrappedValue = LayerNorm(dimensions: c.width, eps: 1e-5)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let fwd = forwardBlocks(x)
        let bwd = backwardBlocks(x[0..., .stride(by: -1), 0...])[0..., .stride(by: -1), 0...]
        if x.dtype == .float16 {
            // float32 island from out_proj to this LayerNorm (see Mamba); back to float16 after the norm.
            let joined = concatenated([fwd + x.asType(.float32), bwd + x.asType(.float32)], axis: -1)
            let projected = matmul(joined, outputProj.weight.asType(.float32).T) + outputProj.bias!.asType(.float32)
            return MLXFast.layerNorm(projected, weight: norm.weight!.asType(.float32), bias: norm.bias!.asType(.float32), eps: 1e-5).asType(.float16)
        }
        return norm(outputProj(concatenated([fwd + x, bwd + x], axis: -1)))
    }
}

final class DualPathMamba: Module {
    @ModuleInfo(key: "time_mamba") var timeMamba: BidirectionalMamba
    @ModuleInfo(key: "freq_mamba") var freqMamba: BidirectionalMamba
    init(_ c: IsolatorConfig) {
        _timeMamba.wrappedValue = BidirectionalMamba(c); _freqMamba.wrappedValue = BidirectionalMamba(c)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), n = x.dim(1), t = x.dim(2), w = x.dim(3)
        var time = x.reshaped([b * n, t, w])
        time = time + timeMamba(time)
        var freq = time.reshaped([b, n, t, w]).transposed(0, 2, 1, 3).reshaped([b * t, n, w])
        freq = freq + freqMamba(freq)
        return freq.reshaped([b, t, n, w]).transposed(0, 2, 1, 3)
    }
}

final class DecoderHead: Module {
    @ModuleInfo var norm: LayerNorm
    @ModuleInfo var fc1: Linear
    @ModuleInfo var fc2: Linear
    init(_ width: Int, _ bins: Int) {
        _norm.wrappedValue = LayerNorm(dimensions: width, eps: 1e-5)
        _fc1.wrappedValue = Linear(width, width); _fc2.wrappedValue = Linear(width, 4 * bins)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { fc2(gelu(fc1(norm(x)))) }
}

final class Decoder: Module {
    @ModuleInfo var condition: Linear
    @ModuleInfo var heads: [DecoderHead]
    let edges: [(Int, Int)]
    init(_ width: Int, _ edges: [(Int, Int)]) {
        self.edges = edges
        _condition.wrappedValue = Linear(2, 2 * width)
        _heads.wrappedValue = edges.map { DecoderHead(width, $0.1 - $0.0) }
    }
    /// features [B, bands, T, W] -> raw [B, bins, T, 4] float32
    func callAsFunction(_ features: MLXArray) -> MLXArray {
        let b = features.dim(0), t = features.dim(2), w = features.dim(3)
        // The controls buffer is [1, 0]: condition(controls) = weight[:, 0] + bias.
        let cond = condition.weight[0..., 0] + condition.bias!
        let scale = cond[..<w].asType(features.dtype), shift = cond[w...].asType(features.dtype)
        let f = features * (1 + scale) + shift
        var outs: [MLXArray] = []
        for (i, head) in heads.enumerated() {
            let bins = edges[i].1 - edges[i].0
            outs.append(head(f[0..., i]).asType(.float32).reshaped([b, t, bins, 4]))
        }
        return concatenated(outs, axis: 2).transposed(0, 2, 1, 3)
    }
}

/// The 46 band encoders and the 46 decoder heads as batched matmuls over runs of equal-width bands (10 runs for the
/// release's band plan): the same LayerNorm and Linear arithmetic per band, stacked once at load. An optimisation of
/// encode() and Decoder, checked against them in the parity harness.
final class GroupedBands {
    struct Run {
        let first: Int, count: Int, bins: Int, start: Int
        let encNormW: MLXArray, encNormB: MLXArray, encW: MLXArray, encB: MLXArray
        let decNormW: MLXArray, decNormB: MLXArray, decW1: MLXArray, decB1: MLXArray, decW2: MLXArray, decB2: MLXArray
    }
    let runs: [Run]
    let scale: MLXArray, shift: MLXArray

    init(_ net: VoiceIsolatorNetwork, dtype: DType) {
        var runs: [Run] = []
        var i = 0
        let edges = net.edges
        while i < edges.count {
            let bins = edges[i].1 - edges[i].0
            var j = i
            while j < edges.count && edges[j].1 - edges[j].0 == bins { j += 1 }
            let r = i..<j
            func stack(_ f: (Int) -> MLXArray) -> MLXArray { stacked(r.map(f), axis: 0).asType(dtype) }
            let enc = net.encoders, heads = net.decoder.heads
            runs.append(Run(
                first: i, count: j - i, bins: bins, start: edges[i].0,
                encNormW: stack { enc[$0].norm.weight! }.expandedDimensions(axis: 1), encNormB: stack { enc[$0].norm.bias! }.expandedDimensions(axis: 1),
                encW: stack { enc[$0].linear.weight.T }, encB: stack { enc[$0].linear.bias! }.expandedDimensions(axis: 1),
                decNormW: stack { heads[$0].norm.weight! }.expandedDimensions(axis: 1), decNormB: stack { heads[$0].norm.bias! }.expandedDimensions(axis: 1),
                decW1: stack { heads[$0].fc1.weight.T }, decB1: stack { heads[$0].fc1.bias! }.expandedDimensions(axis: 1),
                decW2: stack { heads[$0].fc2.weight.T }, decB2: stack { heads[$0].fc2.bias! }.expandedDimensions(axis: 1)))
            i = j
        }
        self.runs = runs
        let w = net.config.width
        let cond = net.decoder.condition.weight[0..., 0] + net.decoder.condition.bias!
        scale = (1 + cond[..<w]).asType(dtype); shift = cond[w...].asType(dtype)
        eval(runs.flatMap { [$0.encNormW, $0.encNormB, $0.encW, $0.encB, $0.decNormW, $0.decNormB, $0.decW1, $0.decB1, $0.decW2, $0.decB2] } + [scale, shift])
    }

    /// comps [B, T, bins, 2] -> tokens [B, bands, T, W] (without the band embedding)
    func encode(_ comps: MLXArray, dtype: DType) -> MLXArray {
        let b = comps.dim(0), t = comps.dim(1)
        var outs: [MLXArray] = []
        for run in runs {
            let g = run.count, w2 = 2 * run.bins
            let x = comps[0..., 0..., run.start..<(run.start + g * run.bins), 0...].reshaped([b * t, g, w2]).transposed(1, 0, 2).asType(.float32)
            // float32 LayerNorm (a bin can reach about 1,000 times the input's peak), then the matmul in `dtype`.
            let normed = (MLXFast.layerNorm(x, weight: nil, bias: nil, eps: 1e-5) * run.encNormW.asType(.float32) + run.encNormB.asType(.float32)).asType(dtype)
            outs.append(matmul(normed, run.encW) + run.encB)  // [g, B*T, W]
        }
        let all = concatenated(outs, axis: 0)
        return all.reshaped([all.dim(0), b, t, all.dim(2)]).transposed(1, 0, 2, 3)
    }

    /// features [B, bands, T, W] -> raw [B, bins, T, 4] float32
    func decode(_ features: MLXArray) -> MLXArray {
        let b = features.dim(0), n = features.dim(1), t = features.dim(2), w = features.dim(3)
        let f = (features * scale + shift).transposed(1, 0, 2, 3).reshaped([n, b * t, w])
        var outs: [MLXArray] = []
        for run in runs {
            var x = f[run.first..<(run.first + run.count)]
            x = MLXFast.layerNorm(x, weight: nil, bias: nil, eps: 1e-5) * run.decNormW + run.decNormB
            x = gelu(matmul(x, run.decW1) + run.decB1)
            let y = (matmul(x, run.decW2) + run.decB2).asType(.float32)  // [g, B*T, 4*bins]
            outs.append(y.reshaped([run.count, b, t, run.bins, 4]).transposed(1, 2, 0, 3, 4).reshaped([b, t, run.count * run.bins, 4]))
        }
        return concatenated(outs, axis: 2).transposed(0, 2, 1, 3)
    }
}

// MARK: - Network

final class STFTConstants {
    /// torch.hann_window(n_fft): periodic.
    let window: MLXArray
    /// Overlap-added squared window of the inverse STFT, per frame count.
    var envelopes: [Int: MLXArray] = [:]
    var grouped: GroupedBands?
    var compiledBlocks: (@Sendable (MLXArray) -> MLXArray)?
    init(nFFT n: Int) {
        window = MLXArray((0..<n).map { Float(0.5 - 0.5 * Foundation.cos(2 * Double.pi * Double($0) / Double(n))) })
    }
}

final class VoiceIsolatorNetwork: Module {
    let config: IsolatorConfig
    let edges: [(Int, Int)]
    @ModuleInfo var encoders: [BandEncoder]
    @ParameterInfo(key: "band_embedding") var bandEmbedding: MLXArray
    @ModuleInfo var blocks: [Module]
    @ModuleInfo(key: "denoise_decoder") var decoder: Decoder
    /// The STFT window and the inverse STFT's envelopes: constants, kept out of the module's parameters.
    private let constants: STFTConstants
    var window: MLXArray { constants.window }
    /// Set by `prepareGroupedBands` after the weights are in: encode and decode then run as batched matmuls.
    var grouped: GroupedBands? { get { constants.grouped } set { constants.grouped = newValue } }

    init(_ c: IsolatorConfig) {
        config = c
        edges = c.edges
        _encoders.wrappedValue = edges.map { BandEncoder(2 * ($0.1 - $0.0), c.width) }
        _bandEmbedding.wrappedValue = MLXArray.zeros([edges.count, c.width])
        _blocks.wrappedValue = c.blockTypes.map { $0 == "transformer" ? DualPathAttention(c) as Module : DualPathMamba(c) as Module }
        _decoder.wrappedValue = Decoder(c.width, edges)
        constants = STFTConstants(nFFT: c.nFFT)
    }

    /// torch.stft(center=True, reflect padding when the clip is longer than n_fft / 2, else zeros), onesided.
    /// audio [B, L] float32 -> (re, im) [B, bins, frames]
    func stft(_ audio: MLXArray) -> (MLXArray, MLXArray) {
        let b = audio.dim(0), l = audio.dim(1), half = config.nFFT / 2, n = config.nFFT, hop = config.hop
        let x = audio.asType(.float32)
        let padded: MLXArray
        if l > half {
            let left = x[0..., 1..<(half + 1)][0..., .stride(by: -1)]
            let right = x[0..., (l - 1 - half)..<(l - 1)][0..., .stride(by: -1)]
            padded = concatenated([left, x, right], axis: 1)
        } else {
            padded = MLX.padded(x, widths: [[0, 0], [half, half]])
        }
        let frames = 1 + l / hop
        let total = padded.dim(1)
        let framed = asStrided(padded, [b, frames, n], strides: [total, hop, 1]) * window
        let spec = MLXFFT.rfft(framed, axis: -1)  // [B, frames, bins]
        return (spec.realPart().transposed(0, 2, 1), spec.imaginaryPart().transposed(0, 2, 1))
    }

    /// torch.istft(center=True, length=L): windowed inverse frames overlap-added and divided by the window envelope.
    func istft(re: MLXArray, im: MLXArray, length: Int) -> MLXArray {
        let b = re.dim(0), frames = re.dim(2), n = config.nFFT, hop = config.hop
        let spec = (re.transposed(0, 2, 1) + im.transposed(0, 2, 1).asImaginary())
        let y = MLXFFT.irfft(spec, n: n, axis: -1) * window  // [B, frames, n]
        let pieces = (n + hop - 1) / hop
        let yp = MLX.padded(y, widths: [[0, 0], [0, 0], [0, pieces * hop - n]]).reshaped([b, frames, pieces, hop])
        var acc = MLXArray.zeros([b, frames + pieces - 1, hop])
        for k in 0..<pieces {
            acc = acc + MLX.padded(yp[0..., 0..., k, 0...], widths: [[0, 0], [k, pieces - 1 - k], [0, 0]])
        }
        let flat = acc.reshaped([b, (frames + pieces - 1) * hop])
        let env = envelope(frames: frames)
        let start = n / 2
        return flat[0..., start..<(start + length)] / env[start..<(start + length)]
    }

    private func envelope(frames: Int) -> MLXArray {
        if let e = constants.envelopes[frames] { return e }
        let n = config.nFFT, hop = config.hop
        let w = (0..<n).map { 0.5 - 0.5 * Foundation.cos(2 * Double.pi * Double($0) / Double(n)) }
        let pieces = (n + hop - 1) / hop
        var env = [Double](repeating: 0, count: (frames + pieces - 1) * hop)
        for f in 0..<frames { for i in 0..<n { env[f * hop + i] += w[i] * w[i] } }
        let e = MLXArray(env.map { Float(Swift.max($0, 1e-11)) })
        constants.envelopes[frames] = e
        return e
    }

    /// Band tokens [B, bands, T, W]: per band, the bins' (re, im) pairs flattened bin-major, LayerNorm and Linear.
    func encode(re: MLXArray, im: MLXArray, dtype: DType) -> MLXArray {
        let b = re.dim(0), t = re.dim(2)
        let comps = stacked([re.transposed(0, 2, 1), im.transposed(0, 2, 1)], axis: -1)  // [B, T, bins, 2]
        if let grouped { return grouped.encode(comps, dtype: dtype) + bandEmbedding.asType(dtype).expandedDimensions(axis: 1) }
        var feats: [MLXArray] = []
        for (i, (s, e)) in edges.enumerated() {
            feats.append(encoders[i](comps[0..., 0..., s..<e, 0...].reshaped([b, t, 2 * (e - s)]).asType(dtype == .float32 ? .float32 : dtype)))
        }
        return stacked(feats, axis: 1) + bandEmbedding.asType(dtype).expandedDimensions(axis: 1)
    }

    func decode(_ f: MLXArray) -> MLXArray { grouped?.decode(f) ?? decoder(f) }

    /// The seven blocks as one compiled MLX graph (elementwise chains fused); weights are explicit inputs, so nothing is
    /// captured as a constant. One compiled graph per input shape (every full window shares one).
    func compileBlocks() {
        constants.compiledBlocks = compile(inputs: [self]) { [unowned self] x in
            var f = x
            for i in 0..<self.blocks.count { f = self.block(i, f) }
            return f
        }
    }

    /// Frames of a full window: the only shape run through the compiled graph (other lengths would each trace and keep
    /// a graph of their own for the worker's lifetime).
    var fullWindowFrames: Int { 1 + Int(config.chunkSeconds * Double(config.sampleRate)) / config.hop }

    func runBlocks(_ x: MLXArray) -> MLXArray {
        if let compiled = constants.compiledBlocks, x.dim(2) == fullWindowFrames { return compiled(x) }
        var f = x
        for i in 0..<blocks.count { f = block(i, f) }
        return f
    }

    func block(_ i: Int, _ x: MLXArray) -> MLXArray {
        switch blocks[i] {
        case let a as DualPathAttention: return a(x)
        case let m as DualPathMamba: return m(x)
        default: fatalError("unknown block")
        }
    }

    /// model.py correction + forward's output: audio + istft(spectrum * mask + residual).
    func voice(audio: MLXArray, re: MLXArray, im: MLXArray, raw: MLXArray) -> MLXArray {
        let mr = 2 * MLX.tanh(raw[.ellipsis, 0]), mi = 2 * MLX.tanh(raw[.ellipsis, 1])
        let c0 = MLX.tanh(raw[.ellipsis, 2]), c1 = MLX.tanh(raw[.ellipsis, 3])
        let norm = MLX.maximum(MLX.sqrt(c0 * c0 + c1 * c1), MLXArray(Float(1)))
        let mag = config.correctionBound * MLX.sqrt(re * re + im * im)
        let outRe = re * mr - im * mi + c0 / norm * mag
        let outIm = re * mi + im * mr + c1 / norm * mag
        return audio.asType(.float32) + istft(re: outRe, im: outIm, length: audio.dim(1))
    }

    /// One equal-length batch of chunks [B, L] (each at most one window) -> isolated voice [B, L] float32.
    func callAsFunction(_ audio: MLXArray, dtype: DType = .float32) -> MLXArray {
        let (re, im) = stft(audio)
        let f = runBlocks(encode(re: re, im: im, dtype: dtype))
        return voice(audio: audio, re: re, im: im, raw: decode(f))
    }
}

/// Checkpoint key -> module key: the maker's numbered Sequential children get names (MLX reads numbers as list indices).
func checkpointKey(_ key: String) -> String? {
    var parts = key.split(separator: ".").map(String.init)
    for i in 1..<parts.count {
        let parent = parts[i - 1], grand = i >= 2 ? parts[i - 2] : ""
        switch (grand, parent, parts[i]) {
        case ("encoders", _, "0"): parts[i] = "norm"
        case ("encoders", _, "1"): parts[i] = "linear"
        case ("heads", _, "0"): parts[i] = "norm"
        case ("heads", _, "1"): parts[i] = "fc1"
        case ("heads", _, "3"): parts[i] = "fc2"
        case (_, "ffn", "0"): parts[i - 1] = "ffn_in"; parts[i] = ""
        case (_, "ffn", "3"): parts[i - 1] = "ffn_out"; parts[i] = ""
        default: break
        }
    }
    return parts.filter { !$0.isEmpty }.joined(separator: ".")
}

/// model.py window_samples + enhance: the window starts of a clip of n samples. Every window is a full one; the last ends
/// at the clip's end. `weight(index, i)` is the maker's linear crossfade weight of sample i in window `index`.
struct WindowPlan {
    let n: Int, chunk: Int, overlap: Int
    let starts: [Int]
    init(n: Int, chunk: Int, overlap: Int) {
        self.n = n; self.chunk = chunk; self.overlap = overlap
        if n <= chunk {
            starts = [0]
        } else {
            var s = Array(stride(from: 0, to: n - chunk, by: chunk - overlap))
            s.append(n - chunk)
            starts = s
        }
    }
    func weight(_ index: Int, _ i: Int) -> Float {
        guard n > chunk else { return 1 }
        let start = starts[index]
        if index > 0 {
            let fadeIn = starts[index - 1] + chunk - overlap - start
            if i < fadeIn { return 0 }
            if overlap > 0 && i < fadeIn + overlap { return linspace(i - fadeIn, overlap, up: true) }
        }
        if overlap > 0 && start + chunk < n && i >= chunk - overlap { return linspace(i - (chunk - overlap), overlap, up: false) }
        return 1
    }
}

/// The plan as explicit (start, weights) pairs: tests only.
func windowPlan(n: Int, chunk: Int, overlap: Int) -> [(start: Int, weight: [Float])] {
    let plan = WindowPlan(n: n, chunk: chunk, overlap: overlap)
    let length = Swift.min(n, chunk)
    return plan.starts.indices.map { k in (plan.starts[k], (0..<length).map { plan.weight(k, $0) }) }
}

/// torch.linspace(0, 1, count)[i] (or 1 to 0), in float32 as torch computes it: start + i * step, the upper half from the end.
private func linspace(_ i: Int, _ count: Int, up: Bool) -> Float {
    guard count > 1 else { return up ? 0 : 1 }
    let start: Float = up ? 0 : 1, end: Float = up ? 1 : 0
    let step = (end - start) / Float(count - 1)
    let half = count / 2
    return i < half ? start + step * Float(i) : end - step * Float(count - 1 - i)
}
