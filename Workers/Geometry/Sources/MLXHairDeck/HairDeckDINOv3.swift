// SPDX-License-Identifier: Apache-2.0
// DINOv3 ViT-L/16 as HairDeck's DinoEncoder runs it (hairdeck/models/imgmodel.py): Meta's torch.hub model with the
// transformers-layout weights of facebook/dinov3-vitl16-pretrain-lvd1689m, `forward_features`, then CLS, the 4 storage
// tokens and the patch tokens after the model's final (affine) norm. The weights keep Meta's DINOv3 License.
import Foundation
import MLX
import MLXFast
import MLXNN

public struct HairDeckDINOConfig: Sendable, Equatable {
    public var hidden = 1024, heads = 16, layers = 24, patch = 16, registers = 4
    public static let released = HairDeckDINOConfig()
    public static var lab: HairDeckDINOConfig { var c = HairDeckDINOConfig(); c.hidden = 64; c.heads = 1; c.layers = 1; return c }
}

final class HairDeckDINOAttention: Module {
    @ModuleInfo(key: "q_proj") var q: Linear
    @ModuleInfo(key: "k_proj") var k: Linear
    @ModuleInfo(key: "v_proj") var v: Linear
    @ModuleInfo(key: "o_proj") var o: Linear
    init(_ d: Int) {
        _q.wrappedValue = Linear(d, d); _k.wrappedValue = Linear(d, d, bias: false)
        _v.wrappedValue = Linear(d, d); _o.wrappedValue = Linear(d, d)
    }
}

final class HairDeckDINOMLP: Module {
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    init(_ d: Int) { _up.wrappedValue = Linear(d, 4 * d); _down.wrappedValue = Linear(4 * d, d) }
}

final class HairDeckLayerScale: Module {
    @ParameterInfo(key: "lambda1") var lambda1: MLXArray
    init(_ d: Int) { _lambda1.wrappedValue = MLXArray.ones([d]) }
}

final class HairDeckDINOLayer: Module {
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "attention") var attention: HairDeckDINOAttention
    @ModuleInfo(key: "mlp") var mlp: HairDeckDINOMLP
    @ModuleInfo(key: "layer_scale1") var ls1: HairDeckLayerScale
    @ModuleInfo(key: "layer_scale2") var ls2: HairDeckLayerScale
    init(_ d: Int) {
        _norm1.wrappedValue = LayerNorm(dimensions: d, eps: 1e-5); _norm2.wrappedValue = LayerNorm(dimensions: d, eps: 1e-5)
        _attention.wrappedValue = HairDeckDINOAttention(d); _mlp.wrappedValue = HairDeckDINOMLP(d)
        _ls1.wrappedValue = HairDeckLayerScale(d); _ls2.wrappedValue = HairDeckLayerScale(d)
    }
}

final class HairDeckDINOEmbeddings: Module {
    @ParameterInfo(key: "cls_token") var cls: MLXArray
    @ParameterInfo(key: "register_tokens") var registers: MLXArray
    /// OHWI (the checkpoint's OIHW is transposed at load).
    @ParameterInfo(key: "patch_weight") var patchWeight: MLXArray
    @ParameterInfo(key: "patch_bias") var patchBias: MLXArray
    init(_ c: HairDeckDINOConfig) {
        _cls.wrappedValue = MLXArray.zeros([1, 1, c.hidden])
        _registers.wrappedValue = MLXArray.zeros([1, c.registers, c.hidden])
        _patchWeight.wrappedValue = MLXArray.zeros([c.hidden, c.patch, c.patch, 3])
        _patchBias.wrappedValue = MLXArray.zeros([c.hidden])
    }
}

public final class HairDeckDINOv3: Module {
    public let config: HairDeckDINOConfig
    @ModuleInfo(key: "embeddings") var embeddings: HairDeckDINOEmbeddings
    @ModuleInfo(key: "layer") var layers: [HairDeckDINOLayer]
    @ModuleInfo(key: "norm") var norm: LayerNorm

    public init(_ c: HairDeckDINOConfig) {
        config = c
        _embeddings.wrappedValue = HairDeckDINOEmbeddings(c)
        _layers.wrappedValue = (0..<c.layers).map { _ in HairDeckDINOLayer(c.hidden) }
        _norm.wrappedValue = LayerNorm(dimensions: c.hidden, eps: 1e-5)
    }

    /// Checkpoint name -> graph name (nil drops `mask_token`); the patch kernel is OIHW -> OHWI.
    public static func load(_ key: String, _ value: MLXArray) -> (String, MLXArray)? {
        switch key {
        case "embeddings.mask_token": return nil
        case "embeddings.patch_embeddings.weight": return ("embeddings.patch_weight", value.transposed(0, 2, 3, 1))
        case "embeddings.patch_embeddings.bias": return ("embeddings.patch_bias", value)
        default: return (key, value)
        }
    }

    /// The rope periods of Meta's checkpoint: `100^(2i / (d/2))`, i < d/4, stored rounded to bfloat16.
    public static func ropePeriods(headDim d: Int) -> [Float] {
        (0..<(d / 4)).map { i in
            let p = Float(pow(100.0, 2.0 * Double(i) / Double(d / 2)))
            return MLXArray(p).asType(.bfloat16).asType(.float32).item(Float.self)
        }
    }

    /// `(cos, sin)` `(gh * gw, d)`: angle `2 pi c / period` for the patch-centre coordinates in [-1, 1] (y then x),
    /// tiled twice (rotate-half layout).
    func rope(_ gh: Int, _ gw: Int) -> (MLXArray, MLXArray) {
        let d = config.hidden / config.heads, periods = Self.ropePeriods(headDim: d)
        var angles = [Float](), twoPi = Float(2 * Double.pi)
        angles.reserveCapacity(gh * gw * d)
        for h in 0..<gh {
            let cy = 2 * ((Float(h) + 0.5) / Float(gh)) - 1
            for w in 0..<gw {
                let cx = 2 * ((Float(w) + 0.5) / Float(gw)) - 1
                let row = periods.map { twoPi * cy / $0 } + periods.map { twoPi * cx / $0 }
                angles += row + row
            }
        }
        let a = MLXArray(angles, [gh * gw, d])
        return (MLX.cos(a), MLX.sin(a))
    }

    /// Pixels `(1, S, S, 3)` already ImageNet-normalised -> tokens `(1, 1 + 4 + (S/16)^2, hidden)`, float32.
    public func callAsFunction(_ pixels: MLXArray, checkpoint: () throws -> Void = {}) throws -> MLXArray {
        let c = config, p = c.patch, gh = pixels.dim(1) / p, gw = pixels.dim(2) / p
        let d = c.hidden / c.heads, prefix = 1 + c.registers
        var pe = conv2d(half(pixels), half(embeddings.patchWeight), stride: IntOrPair(p), padding: IntOrPair(0))
        pe = f32(pe).reshaped([1, gh * gw, c.hidden]) + f32(embeddings.patchBias)
        // float32 residual stream: DINOv3-L's residual exceeds FP16's range from layer 0 on (see MLXTrellis DINOv3)
        var h = concatenated([f32(embeddings.cls), f32(embeddings.registers), pe], axis: 1)
        let (cosA, sinA) = rope(gh, gw)
        let cosR = cosA.reshaped([1, 1, gh * gw, d]), sinR = sinA.reshaped([1, 1, gh * gw, d])
        func applyRope(_ x: MLXArray) -> MLXArray {
            let pre = x[0..., 0..., ..<prefix], pat = x[0..., 0..., prefix...]
            let rot = concatenated([-pat[0..., 0..., 0..., (d / 2)...], pat[0..., 0..., 0..., ..<(d / 2)]], axis: -1)
            return concatenated([pre, pat * cosR + rot * sinR], axis: 2)
        }
        let n = h.dim(1)
        for layer in layers {
            try checkpoint()
            let x = layerNorm(h, weight: layer.norm1.weight, bias: layer.norm1.bias, eps: 1e-5)
            func heads(_ y: MLXArray) -> MLXArray { y.reshaped([1, n, c.heads, d]).transposed(0, 2, 1, 3) }
            let q = applyRope(heads(lin16(layer.attention.q, x))), k = applyRope(heads(lin16(layer.attention.k, x)))
            let v = heads(lin16(layer.attention.v, x))
            let a = MLXFast.scaledDotProductAttention(queries: half(q), keys: half(k), values: half(v), scale: 1 / Float(d).squareRoot(), mask: .none)
            h += lin16(layer.attention.o, a.transposed(0, 2, 1, 3).reshaped([1, n, c.hidden])) * f32(layer.ls1.lambda1)
            let y = layerNorm(h, weight: layer.norm2.weight, bias: layer.norm2.bias, eps: 1e-5)
            let up = gelu(lin16(layer.mlp.up, y))
            // the down projection reaches ~5e4 on ordinary images: an exact 1/8 keeps the FP16 matmul in range
            let down = f32(matmul(half(up * Float(0.125)), half(layer.mlp.down.weight).T)) * 8 + f32(layer.mlp.down.bias!)
            h += down * f32(layer.ls2.lambda1)
            eval(h)
        }
        return layerNorm(h, weight: norm.weight, bias: norm.bias, eps: 1e-5)
    }

    /// The model input from a crop `(S, S, 3)` of bytes as float 0...255: `(x / 255 - mean) / std`, `(1, S, S, 3)`.
    public static func normalize(_ crop: MLXArray) -> MLXArray {
        let mean = MLXArray([Float(0.485), 0.456, 0.406]), std = MLXArray([Float(0.229), 0.224, 0.225])
        return expandedDimensions((f32(crop) / 255 - mean) / std, axis: 0)
    }
}
