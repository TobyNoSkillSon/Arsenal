// SPDX-License-Identifier: MIT
import Foundation
import MLX
import MLXNN

/// Shared maths. Activations are FP16; every norm reduces in float32 (the residual streams carry outlier
/// channels near 25,000 whose squares overflow FP16).
enum MirageOps {
    /// Zero-centred RMS norm of the engine (`zcrms_norm`): x / sqrt(mean(x^2) + 1e-6) * (1 + scale), last axis.
    static func zcrms(_ x: MLXArray, _ onePlusScale: MLXArray, out: DType = .float16) -> MLXArray {
        let x32 = x.asType(.float32)
        return (x32 * rsqrt(mean(x32 * x32, axis: -1, keepDims: true) + 1e-6) * onePlusScale).asType(out)
    }
    static func rmsUnit(_ x: MLXArray) -> MLXArray {
        let x32 = x.asType(.float32)
        return x32 * rsqrt(mean(x32 * x32, axis: -1, keepDims: true) + 1e-6)
    }
    /// Depthwise 3x3 conv, zero padding 1. x [B, H, W, C], w [C, 3, 3, 1].
    static func depthwise(_ x: MLXArray, _ w: MLXArray, stride: IntOrPair = 1) -> MLXArray {
        conv2d(x, w, stride: stride, padding: 1, groups: x.dim(-1))
    }
    /// Nearest 2x upsample of [H, W, C].
    static func up2(_ x: MLXArray) -> MLXArray { repeated(repeated(x, count: 2, axis: 0), count: 2, axis: 1) }
    /// [rows, cols] grid mask with the top-left `validRows x validCols` cells set, as [rows, cols, 1] FP16.
    static func gridMask(_ side: Int, validRows: Int, validCols: Int) -> MLXArray {
        var m = [Float16](repeating: 0, count: side * side)
        for r in 0..<min(validRows, side) { for c in 0..<min(validCols, side) { m[r * side + c] = 1 } }
        return MLXArray(m, [side, side, 1])
    }
}

/// The vision encoder (`whistle::Engine::vision_encode`): letterboxed 512x512 canvas -> 256 tokens + stem levels.
public struct MirageEncoderOutput {
    /// Final tokens [256, 512] (enc_norm(x) + level memory, zero on invalid cells), FP16. Engine+0xed8.
    public let tokens: MLXArray
    /// Stem stages 1, 2, 3 (post-SiLU, zero outside content): [128,128,64], [64,64,128], [32,32,256].
    public let stage1: MLXArray, stage2: MLXArray, stage3: MLXArray
    /// Token validity [256] (row < newH/32 and col < newW/32).
    public let mask: [Bool]
    public let newWidth: Int, newHeight: Int
}

public struct MirageEncoder {
    let w: MirageWeights
    public init(_ weights: MirageWeights) { w = weights }

    /// canvas: [512 * 512 * 3] RGB bytes (content top-left, pad 128); newWidth/newHeight: content size, multiples of 32.
    public func callAsFunction(canvas: [UInt8], newWidth: Int, newHeight: Int, check: () throws -> Void = {}) throws -> MirageEncoderOutput {
        let pixels = (MLXArray(canvas, [1, 512, 512, 3]).asType(.float32) * Float(1 / 127.5) - 1).asType(.float16)
        // Stem: conv 3x3 s2 + norm, then four [SiLU, depthwise 3x3 s2, 1x1, norm] stages; zero outside the content.
        func valid(_ side: Int, _ factor: Int) -> MLXArray {
            MirageOps.gridMask(side, validRows: (newHeight + factor - 1) / factor, validCols: (newWidth + factor - 1) / factor).expandedDimensions(axis: 0)
        }
        var y = MirageOps.zcrms(conv2d(pixels, w.conv("stem/w0"), stride: 2, padding: 1), w.norm("stem/norm_0/scale")) * valid(256, 2)
        var stages: [MLXArray] = []
        for i in 1...4 {
            let a = silu(y)
            stages.append(a)
            let d = MirageOps.depthwise(a, w.depthwise("stem/dw_\(i)"), stride: 2)
            let side = 512 >> (i + 1)
            y = MirageOps.zcrms(matmul(d, w["stem/pw_\(i)/kernel"]), w.norm("stem/norm_\(i)/scale")) * valid(side, 2 << i)
        }
        let rows = max(newHeight >> 5, 1), cols = max(newWidth >> 5, 1)
        let tokenMask = MirageOps.gridMask(16, validRows: rows, validCols: cols).reshaped([256, 1])
        // The residual stream is float32 (an accumulator of 260 x 512): its outlier channels reach about 25,000, 40% of
        // FP16's range. Every matmul input is a norm output and runs FP16.
        var x = (silu(y).reshaped([256, 512]) * tokenMask).asType(.float32)
        try check()
        for b in 0..<16 { x = body(x, b, tokenMask) }
        eval(x); try check()
        // Registers, then 12 attention blocks with the level memory tapped on each block input.
        x = concatenated([x, w["registers"].asType(.float32)], axis: 0)
        let mask260 = concatenated([tokenMask, MLXArray.ones([4, 1], dtype: .float16)], axis: 0)
        let keyBias = MLX.where(mask260.reshaped([1, 1, 1, 260]) .> 0, MLXArray(Float16(0)), MLXArray(Float16(-30000)))
        let (cos, sin) = Self.rope
        var memory = MLXArray.zeros([256, 512], dtype: .float32)
        for i in 0..<12 {
            let level = MirageOps.zcrms(x[0..<256], w.norm("level_norm_\(i)/scale"), out: .float32) * w["level_gates"][i].asType(.float32)
            // swiftlint:disable:next shorthand_operator
            memory = memory + level * tokenMask
            x = top(x, i, mask260, keyBias, cos, sin)
            if i % 4 == 3 { eval(x, memory); try check() }
        }
        let tokens = ((MirageOps.zcrms(x[0..<256], w.norm("enc_norm/scale"), out: .float32) + memory) * tokenMask).asType(.float16)
        eval(tokens, stages[1], stages[2], stages[3])
        var mask = [Bool](repeating: false, count: 256)
        for r in 0..<rows { for c in 0..<cols { mask[r * 16 + c] = true } }
        return MirageEncoderOutput(
            tokens: tokens, stage1: stages[1].squeezed(axis: 0), stage2: stages[2].squeezed(axis: 0), stage3: stages[3].squeezed(axis: 0),
            mask: mask, newWidth: newWidth, newHeight: newHeight)
    }

    /// HConvGLU update (`vision_hconv_tile`): per token, channels mixed by three folded Walsh/band maps.
    func hconv(_ x: MLXArray, _ prefix: String) -> MLXArray {
        let h = w.hconv(prefix)
        let xn = MirageOps.zcrms(x, w.norm(prefix + "hconv_norm/scale"))
        let g = matmul(xn, h.gate) + h.bias, v = matmul(xn, h.value)
        return matmul(geluApproximate(g) * v, h.out)
    }

    /// Body block: gated depthwise mix, then HConvGLU with GRN. x [256, 512] token-major.
    func body(_ x: MLXArray, _ b: Int, _ mask: MLXArray) -> MLXArray {
        let p = "body_\(b)/"
        let xn = MirageOps.zcrms(x, w.norm(p + "mix_norm/scale")).reshaped([1, 16, 16, 512])
        let v = MirageOps.depthwise(xn, w.depthwise(p + "mix/dw_value")) + w[p + "mix/b_value"]
        let g = MirageOps.depthwise(xn, w.depthwise(p + "mix/dw_gate")) + w[p + "mix/b_gate"]
        let down = MirageOps.depthwise(v * silu(g), w.depthwise(p + "mix/dw_down")).reshaped([256, 512])
        let m32 = mask.asType(.float32)
        var x = x + down.asType(.float32) * m32
        let y = hconv(x, p).asType(.float32)
        let masked = y * m32
        let gc = sqrt(sum(masked * masked, axis: 0) + 1e-6)
        let nx = gc / (mean(gc) + 1e-6)
        let update = y * (1 + w[p + "grn/gamma"].asType(.float32) * nx) + w[p + "grn/beta"].asType(.float32)
        // swiftlint:disable:next shorthand_operator
        x = x + update * m32
        return x
    }

    /// Attention block (`vision_top`): gated GQA attention (4 query heads, 1 KV head, 2D RoPE on image tokens),
    /// then HConvGLU. x [260, 512].
    func top(_ x: MLXArray, _ i: Int, _ mask: MLXArray, _ keyBias: MLXArray, _ cos: MLXArray, _ sin: MLXArray) -> MLXArray {
        let p = "top_\(i)/"
        let h = MirageOps.zcrms(x, w.norm(p + "attn_norm/scale"))
        var q = matmul(h, w[p + "self_attn/q_proj/kernel"]).reshaped([260, 4, 32])
        var k = matmul(h, w[p + "self_attn/k_proj/kernel"]).reshaped([260, 1, 32])
        let v = matmul(h, w[p + "self_attn/v_proj/kernel"]).reshaped([260, 1, 64])
        let gate = matmul(h, w[p + "self_attn/gate_proj/kernel"])
        q = Self.rotate(MirageOps.zcrms(q, w.norm(p + "self_attn/q_norm/scale")), cos, sin)
        k = Self.rotate(MirageOps.zcrms(k, w.norm(p + "self_attn/k_norm/scale")), cos, sin)
        let o = MLXFast.scaledDotProductAttention(
            queries: q.transposed(1, 0, 2).expandedDimensions(axis: 0), keys: k.transposed(1, 0, 2).expandedDimensions(axis: 0),
            values: v.transposed(1, 0, 2).expandedDimensions(axis: 0), scale: 1 / Float(32).squareRoot(), mask: keyBias)
        let heads = o.squeezed(axis: 0).transposed(1, 0, 2).reshaped([260, 256]) * sigmoid(gate)
        let attn = MirageOps.zcrms(matmul(heads, w[p + "self_attn/out_proj/kernel"]), w.norm(p + "post_attn_norm/scale"))
        let g = 1 / (1 + Foundation.exp(-w.scalar(p + "attn_gate")))
        let m32 = mask.asType(.float32)
        var x = x + attn.asType(.float32) * g * m32
        // swiftlint:disable:next shorthand_operator
        x = x + hconv(x, p).asType(.float32) * m32
        return x
    }

    /// 2D RoPE tables for 260 rows (registers: identity): pairs 0..7 rotate with the row, 8..15 with the column,
    /// freq_j = 10000^(-j/8); [260, 1, 16] each.
    static let rope: (MLXArray, MLXArray) = {
        var c = [Float](repeating: 1, count: 260 * 16), s = [Float](repeating: 0, count: 260 * 16)
        for t in 0..<256 {
            let r = Double(t / 16), col = Double(t % 16)
            for j in 0..<8 {
                let f = Foundation.pow(10000.0, -Double(j) / 8)
                c[t * 16 + j] = Float(Foundation.cos(r * f)); s[t * 16 + j] = Float(Foundation.sin(r * f))
                c[t * 16 + 8 + j] = Float(Foundation.cos(col * f)); s[t * 16 + 8 + j] = Float(Foundation.sin(col * f))
            }
        }
        return (MLXArray(c, [260, 1, 16]), MLXArray(s, [260, 1, 16]))
    }()

    /// Rotate-half on 32-d heads: (a, b) -> (a cos - b sin, a sin + b cos), computed in float32.
    static func rotate(_ z: MLXArray, _ cos: MLXArray, _ sin: MLXArray) -> MLXArray {
        let z32 = z.asType(.float32)
        let a = z32[.ellipsis, 0..<16], b = z32[.ellipsis, 16..<32]
        return concatenated([a * cos - b * sin, a * sin + b * cos], axis: -1).asType(.float16)
    }
}
