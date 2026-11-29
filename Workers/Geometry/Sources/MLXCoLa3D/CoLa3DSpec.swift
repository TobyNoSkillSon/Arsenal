// SPDX-License-Identifier: MIT
import Foundation
import MLX
import MLXFast
import MLXTrellis

/// Dimensions of CoLa3D's decomposition head, from the maker's `configs/train/cola3d/free_q8.json`.
public struct CoLa3DHeadConfig: Sendable, Equatable {
    public var hidden = 768, heads = 12, layers = 6, queries = 8, latent = 32, utonia = 576, image = 1024
    public var imageCrossAttention = true
    public static let freeQ8 = CoLa3DHeadConfig()
    /// Random-weight lab layout: the same graph at toy widths.
    public static let lab = CoLa3DHeadConfig(hidden: 24, heads: 2, layers: 1, queries: 4, latent: 32, utonia: 30, image: 64)
    public var headDim: Int { hidden / heads }

    /// Checkpoint names and shapes (`pat.*` backbone, `mask_decoder.*`), exactly as the maker's state dict stores them.
    public func shapes() -> [String: [Int]] {
        var r: [String: [Int]] = [:]
        let c = hidden
        func lin(_ n: String, _ i: Int, _ o: Int) { r[n + ".weight"] = [o, i]; r[n + ".bias"] = [o] }
        func ln(_ n: String) { r[n + ".weight"] = [c]; r[n + ".bias"] = [c] }
        lin("pat.latent_proj", latent, c); lin("pat.utonia_proj", utonia, c); ln("pat.latent_ln"); ln("pat.utonia_ln")
        lin("pat.fusion_proj", 2 * c, c)
        if imageCrossAttention { lin("pat.img_proj", image, c) }
        lin("pat.part_index_embedder.mlp.0", 64, c); lin("pat.part_index_embedder.mlp.2", c, c)
        for i in 0..<layers {
            let p = "pat.blocks.\(i)."
            ln(p + "q_norm1"); lin(p + "q_to_qkv", c, 3 * c); lin(p + "q_self_attn_out", c, c)
            if imageCrossAttention {
                ln(p + "img_norm"); lin(p + "img_to_kv", c, 2 * c)
                ln(p + "q_norm_img"); lin(p + "q_to_q_img", c, c); lin(p + "q_img_out", c, c)
                ln(p + "p_norm_img"); lin(p + "p_to_q_img", c, c); lin(p + "p_img_out", c, c)
            }
            ln(p + "q_norm2"); ln(p + "p_norm_p2q"); lin(p + "p_to_kv", c, 2 * c); lin(p + "q_to_q_p2q", c, c); lin(p + "p2q_out", c, c)
            ln(p + "p_norm"); lin(p + "p_to_q_q2p", c, c); lin(p + "q_to_kv_q2p", c, 2 * c); lin(p + "q2p_out", c, c)
            r[p + "q2p_q_rms_norm.gamma"] = [heads, headDim]; r[p + "q2p_k_rms_norm.gamma"] = [heads, headDim]
            ln(p + "p_norm_ff"); ln(p + "q_norm_ff")
            lin(p + "p_mlp.mlp.0", c, 4 * c); lin(p + "p_mlp.mlp.2", 4 * c, c)
            lin(p + "q_mlp.0", c, 4 * c); lin(p + "q_mlp.2", 4 * c, c)
        }
        ln("pat.p_final_norm"); ln("pat.q_final_norm")
        r["mask_decoder.temperature"] = [1]
        lin("mask_decoder.point_proj", c, c); lin("mask_decoder.query_proj", c, c)
        return r
    }
}

/// Utonia (PointTransformerV3 encoder) dimensions, from the `config` stored in Pointcept/Utonia `utonia.pth`.
public struct UtoniaConfig: Sendable, Equatable {
    public var channels = [54, 108, 216, 432, 576]
    public var depths = [3, 3, 3, 12, 3]
    public var heads = [3, 6, 12, 24, 32]
    public var patch = 1024
    public var inChannels = 9
    public var orders = UtoniaOrder.allCases
    public static let base = UtoniaConfig()
    public static let lab = UtoniaConfig(channels: [6, 12, 18, 24, 30], depths: [1, 1, 1, 1, 1], heads: [1, 2, 3, 4, 5], patch: 16)

    /// Checkpoint names after Get drops the `state_dict.` prefix, the RoPE `inv_freq` buffers (constants, checked at Get)
    /// and the unused `embedding.mask_token`.
    public func shapes() -> [String: [Int]] {
        var r: [String: [Int]] = [:]
        func lin(_ n: String, _ i: Int, _ o: Int) { r[n + ".weight"] = [o, i]; r[n + ".bias"] = [o] }
        func ln(_ n: String, _ c: Int) { r[n + ".weight"] = [c]; r[n + ".bias"] = [c] }
        lin("embedding.stem.linear", inChannels, channels[0]); ln("embedding.stem.norm", channels[0])
        for s in channels.indices {
            let c = channels[s]
            if s > 0 { lin("enc.enc\(s).down.proj", channels[s - 1], c); ln("enc.enc\(s).down.norm.0", c) }
            for i in 0..<depths[s] {
                let p = "enc.enc\(s).block\(i)."
                r[p + "cpe.0.weight"] = [c, 3, 3, 3, c]; r[p + "cpe.0.bias"] = [c]
                lin(p + "cpe.1", c, c); ln(p + "cpe.2", c); ln(p + "norm1.0", c); ln(p + "norm2.0", c)
                lin(p + "attn.qkv", c, 3 * c); lin(p + "attn.proj", c, c)
                lin(p + "mlp.0.fc1", c, 4 * c); lin(p + "mlp.0.fc2", 4 * c, c)
            }
        }
        return r
    }
}

/// The four serialization curves Utonia's blocks cycle through (block i uses order i % 4).
public enum UtoniaOrder: String, CaseIterable, Sendable { case z, zTrans = "z-trans", hilbert, hilbertTrans = "hilbert-trans" }

/// Inventory of every CoLa3D component as Load reads it from the converted snapshot.
public struct CoLa3DSpec {
    public let lab: Bool
    public let trellis: TrellisShapeSpec
    public let head: CoLa3DHeadConfig
    public let utonia: UtoniaConfig
    public init(lab: Bool) {
        self.lab = lab; trellis = TrellisShapeSpec(lab: lab); head = lab ? .lab : .freeQ8; utonia = lab ? .lab : .base
    }
    /// Component → (converted file, shapes). Flows and the geometry decoder are TRELLIS.2's layouts with CoLa3D's weights.
    public static let files: [String: String] = [
        "struct_flow": "ckpts/ss_flow_q8.safetensors", "shape_flow": "ckpts/slat_flow_q8.safetensors",
        "geometry_dec": "ckpts/geometry_decoder.safetensors", "head": "ckpts/cola3d_free_q8.safetensors",
        "utonia": "components/cola3d-utonia/utonia.safetensors",
        "struct_dec": "components/cola3d-structure-decoder/ckpts/ss_dec_conv3d_16l8_fp16.safetensors",
        "dino": "components/cola3d-dinov3/model.safetensors"
    ]
    public var components: [String: [String: [Int]]] {
        [
            "struct_flow": trellis.flow(input: 8, output: 8), "shape_flow": trellis.flow(input: 32, output: 32),
            "geometry_dec": trellis.slatDecoder(texture: false), "struct_dec": trellis.sparseStructureDecoder(), "dino": trellis.dino(),
            "head": head.shapes(), "utonia": utonia.shapes()
        ]
    }
}

/// Small numeric helpers shared by the head and Utonia (FP16 activations, FP32 statistics).
enum CoLa3DOps {
    static func linear(_ w: TrellisWeights, _ name: String, _ x: MLXArray) -> MLXArray {
        w.matrix(name + ".weight")(x.asType(.float16)) + w[name + ".bias"]!
    }
    /// LayerNorm computed in FP32 and returned in the input's dtype (the maker's LayerNorm32; nn.LayerNorm in Utonia).
    static func layerNorm(_ w: TrellisWeights, _ name: String, _ x: MLXArray, eps: Float) -> MLXArray {
        let xf = x.asType(.float32)
        let mean = xf.mean(axis: -1, keepDims: true), d = xf - mean
        let v = (d * d).mean(axis: -1, keepDims: true)
        let out = d * MLX.rsqrt(v + eps) * w[name + ".weight"]!.asType(.float32) + w[name + ".bias"]!.asType(.float32)
        return out.asType(x.dtype)
    }
    static func geluTanh(_ x: MLXArray) -> MLXArray {
        let xf = x.asType(.float32)
        return (0.5 * xf * (1 + MLX.tanh(0.7978845608028654 * (xf + 0.044715 * xf * xf * xf)))).asType(x.dtype)
    }
    static func geluErf(_ x: MLXArray) -> MLXArray {
        let xf = x.asType(.float32)
        return (0.5 * xf * (1 + MLX.erf(xf * 0.7071067811865476))).asType(x.dtype)
    }
    /// Softmax attention. q [Lq, H, D], k/v [Lk, H, D] (one sequence) → [Lq, H*D].
    static func attention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray) -> MLXArray {
        let lq = q.dim(0), h = q.dim(1), d = q.dim(2)
        let out = MLXFast.scaledDotProductAttention(
            queries: q.transposed(1, 0, 2).expandedDimensions(axis: 0).asType(.float16),
            keys: k.transposed(1, 0, 2).expandedDimensions(axis: 0).asType(.float16),
            values: v.transposed(1, 0, 2).expandedDimensions(axis: 0).asType(.float16),
            scale: Float(1 / Double(d).squareRoot()), mask: nil)
        return out[0].transposed(1, 0, 2).reshaped([lq, h * d])
    }
}
