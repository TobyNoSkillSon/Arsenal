// SPDX-License-Identifier: MIT
import Foundation
import MLX
import MLXTrellis

/// CoLa3D's decomposition head: the CoLa3DBackbone (points ↔ part queries ↔ image tokens, RoPE) and the cosine
/// MaskDecoder, Free mode (positional part queries). FP16 weights and activations, FP32 norms, RoPE and logits.
public final class CoLa3DHead {
    let w: TrellisWeights
    public let config: CoLa3DHeadConfig
    public init(weights: TrellisWeights, config: CoLa3DHeadConfig) { w = weights; self.config = config }

    func lin(_ name: String, _ x: MLXArray) -> MLXArray { CoLa3DOps.linear(w, name, x) }
    func ln(_ name: String, _ x: MLXArray) -> MLXArray { CoLa3DOps.layerNorm(w, name, x, eps: 1e-6) }

    /// `compute_input_features` for `latent_utonia_1024`: LN(latent_proj) ⊕ LN(utonia_proj) → fusion_proj.
    public func inputFeatures(latent: MLXArray, utonia: MLXArray) -> MLXArray {
        let a = ln("pat.latent_ln", lin("pat.latent_proj", latent)), b = ln("pat.utonia_ln", lin("pat.utonia_proj", utonia))
        return lin("pat.fusion_proj", MLX.concatenated([a, b], axis: -1))
    }

    /// PartIndexEmbedder: sinusoidal(i / Q, 64) → Linear, SiLU, Linear.
    public func partQueries() -> MLXArray {
        let q = config.queries, half = 32
        let index = MLXArray((0..<q).map { Float($0) / Float(q) }).reshaped([q, 1])
        let freqs = MLX.exp(MLXArray((0..<half).map { Float($0) }) * Float(-Foundation.log(10000.0) / Double(half))).reshaped([1, half])
        let args = index * freqs
        let embedding = MLX.concatenated([MLX.sin(args), MLX.cos(args)], axis: -1).asType(.float16)
        let h = lin("pat.part_index_embedder.mlp.0", embedding)
        return lin("pat.part_index_embedder.mlp.2", h * MLX.sigmoid(h))
    }

    /// RoPE phases [L, headDim/2, 2] for integer 3-D positions [L, 3] (queries use (i, i, i)).
    func phases(_ xyz: MLXArray) -> MLXArray {
        let l = xyz.dim(0)
        return sparseRopePhases(coords: MLX.concatenated([MLXArray.zeros([l, 1], dtype: .int32), xyz.asType(.int32)], axis: 1), headDim: config.headDim)
    }
    func rope(_ x: MLXArray, _ phases: MLXArray) -> MLXArray {
        RoPE.apply(x.asType(.float32).expandedDimensions(axis: 0), phasesCosSin: phases)[0].asType(.float16)
    }
    func rms(_ x: MLXArray, _ gamma: String) -> MLXArray {
        let f = x.asType(.float32)
        let n = MLX.maximum(MLX.sqrt((f * f).sum(axis: -1, keepDims: true)), 1e-12)
        return (f / n * w[gamma]!.asType(.float32).expandedDimensions(axis: 0) * Float(Double(config.headDim).squareRoot())).asType(.float16)
    }

    /// One CoLa3DBlock (`_forward_impl`, use_rope, qk_rms_norm). p [N, C] points, q [Q, C] queries, img [M, C] tokens.
    public func block(_ i: Int, p p0: MLXArray, q q0: MLXArray, image: MLXArray?, pPhases: MLXArray, qPhases: MLXArray) -> (MLXArray, MLXArray) {
        let pre = "pat.blocks.\(i).", h = config.heads, d = config.headDim, nq = q0.dim(0), np = p0.dim(0)
        var p = p0, q = q0
        // query self-attention
        let qkv = lin(pre + "q_to_qkv", ln(pre + "q_norm1", q)).reshaped([nq, 3, h, d])
        let qq = rope(qkv[0..., 0], qPhases), qk = rope(qkv[0..., 1], qPhases)
        q = MLX.add(q, lin(pre + "q_self_attn_out", CoLa3DOps.attention(qq, qk, qkv[0..., 2])))
        // image cross-attention, for queries and points
        if let image, config.imageCrossAttention {
            let m = image.dim(0)
            let kv = lin(pre + "img_to_kv", ln(pre + "img_norm", image)).reshaped([m, 2, h, d])
            let ik = kv[0..., 0], iv = kv[0..., 1]
            let qi = lin(pre + "q_to_q_img", ln(pre + "q_norm_img", q)).reshaped([nq, h, d])
            q = MLX.add(q, lin(pre + "q_img_out", CoLa3DOps.attention(qi, ik, iv)))
            let pi = lin(pre + "p_to_q_img", ln(pre + "p_norm_img", p)).reshaped([np, h, d])
            p = MLX.add(p, lin(pre + "p_img_out", CoLa3DOps.attention(pi, ik, iv)))
        }
        // points → queries
        let qp = rope(lin(pre + "q_to_q_p2q", ln(pre + "q_norm2", q)).reshaped([nq, h, d]), qPhases)
        let pkv = lin(pre + "p_to_kv", ln(pre + "p_norm_p2q", p)).reshaped([np, 2, h, d])
        q = MLX.add(q, lin(pre + "p2q_out", CoLa3DOps.attention(qp, rope(pkv[0..., 0], pPhases), pkv[0..., 1])))
        // queries → points (keys from the un-normalized queries, as the maker's block does)
        var pq = lin(pre + "p_to_q_q2p", ln(pre + "p_norm", p)).reshaped([np, h, d])
        let qkv2 = lin(pre + "q_to_kv_q2p", q).reshaped([nq, 2, h, d])
        pq = rope(rms(pq, pre + "q2p_q_rms_norm.gamma"), pPhases)
        let k2 = rope(rms(qkv2[0..., 0], pre + "q2p_k_rms_norm.gamma"), qPhases)
        p = MLX.add(p, lin(pre + "q2p_out", CoLa3DOps.attention(pq, k2, qkv2[0..., 1])))
        // feed-forward
        p = MLX.add(p, lin(pre + "p_mlp.mlp.2", CoLa3DOps.geluTanh(lin(pre + "p_mlp.mlp.0", ln(pre + "p_norm_ff", p)))))
        q = MLX.add(q, lin(pre + "q_mlp.2", CoLa3DOps.geluTanh(lin(pre + "q_mlp.0", ln(pre + "q_norm_ff", q)))))
        return (p, q)
    }

    /// Image tokens after `img_proj` ([M, 1024] DINOv3 features → [M, C]).
    public func imageTokens(_ features: MLXArray) -> MLXArray? {
        config.imageCrossAttention ? lin("pat.img_proj", features) : nil
    }

    /// Full head: per-point mask logits [N, Q] (FP32) for latent [N, 32], Utonia features [N, 576] at voxel coords
    /// [N, 3] (64³ grid) and the 512-px DINOv3 tokens [M, 1024].
    public func callAsFunction(latent: MLXArray, utonia: MLXArray, coords: MLXArray, image: MLXArray, checkpoint: () throws -> Void = {}) rethrows
        -> (logits: MLXArray, points: MLXArray, queries: MLXArray)
    {
        var p = inputFeatures(latent: latent, utonia: utonia)
        var q = partQueries()
        let pPhases = phases(coords)
        let qIndex = MLXArray((0..<config.queries).flatMap { [Int32($0), Int32($0), Int32($0)] }).reshaped([config.queries, 3])
        let qPhases = phases(qIndex)
        let tokens = imageTokens(image)
        for i in 0..<config.layers {
            try checkpoint()
            (p, q) = block(i, p: p, q: q, image: tokens, pPhases: pPhases, qPhases: qPhases)
            eval(p, q)
        }
        p = ln("pat.p_final_norm", p); q = ln("pat.q_final_norm", q)
        return (maskLogits(points: p, queries: q), p, q)
    }

    /// Cosine MaskDecoder: normalize(point_proj(p)) · normalize(query_proj(q))ᵀ / temperature, in FP32.
    public func maskLogits(points: MLXArray, queries: MLXArray) -> MLXArray {
        func unit(_ x: MLXArray) -> MLXArray {
            let f = x.asType(.float32)
            return f / MLX.maximum(MLX.sqrt((f * f).sum(axis: -1, keepDims: true)), 1e-12)
        }
        let a = unit(lin("mask_decoder.point_proj", points)), b = unit(lin("mask_decoder.query_proj", queries))
        return MLX.matmul(a, b.transposed()) / w["mask_decoder.temperature"]!.asType(.float32)
    }
}
