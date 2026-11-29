// SPDX-License-Identifier: MIT
import Foundation
import MLX
import MLXNN

/// Mirage's 8-layer text decoder (the engine's Whistle decoder: mHC lanes, engrams, tapped GQA self-attention,
/// cross-attention to the vision memory, Hadamard MLP), one position per `step`.
public final class MirageDecoder {
    static let layers = 8, lanes = 4, dim = 512, heads = 8, kvHeads = 2, qk = 48, vd = 64
    static let sites = [3: 0, 7: 1], orders = [2, 3], hashes = 2, slots = 18432
    let w: MirageWeights
    let crossK: [MLXArray], crossV: [MLXArray]
    var tokens: [Int] = []
    var raw: [[(MLXArray, MLXArray, MLXArray)]] // pre-tap q/k/v projections per layer (last 2 kept)
    var keys: [MLXArray?], values: [MLXArray?] // [1, 2, t, 48] / [1, 2, t, 64]
    var engramValues: [[MLXArray]] = [[], []] // value projections per site (last 10 kept)
    let gates: [Float], crossGates: [Float]
    let embedding: MLXArray, embeddingT: MLXArray

    /// memory: cross-attention rows [M, 512] FP16 (kept cells + slots).
    public init(_ weights: MirageWeights, memory: MLXArray) {
        w = weights
        var ks: [MLXArray] = [], vs: [MLXArray] = []
        for l in 0..<Self.layers {
            let k = matmul(memory, Self.layer(w, "cross_attn/k_proj/kernel", l)).reshaped([-1, Self.heads, Self.qk])
            let kn = MirageOps.zcrms(k, 1 + Self.layer(w, "cross_attn/k_norm/scale", l).asType(.float32))
            let v = matmul(memory, Self.layer(w, "cross_attn/v_proj/kernel", l)).reshaped([-1, Self.heads, Self.vd])
            ks.append(kn.transposed(1, 0, 2).expandedDimensions(axis: 0)); vs.append(v.transposed(1, 0, 2).expandedDimensions(axis: 0))
        }
        eval(ks + vs)
        crossK = ks; crossV = vs
        raw = Array(repeating: [], count: Self.layers)
        keys = Array(repeating: nil, count: Self.layers); values = Array(repeating: nil, count: Self.layers)
        let sig: (Float) -> Float = { 1 / (1 + Foundation.exp(-$0)) }
        gates = (0..<Self.layers).map { sig(weights.scalar("stack/layers/block/attn_gate", $0)) }
        crossGates = (0..<Self.layers).map { sig(weights.scalar("stack/layers/block/cross_gate", $0)) }
        embedding = weights["embedding/embedding"]
        embeddingT = weights.cached("embT") { weights["embedding/embedding"].transposed() }
    }

    static func layer(_ w: MirageWeights, _ name: String, _ l: Int) -> MLXArray { w["stack/layers/block/" + name][l] }
    func p(_ name: String, _ l: Int) -> MLXArray { Self.layer(w, name, l) }
    func n(_ name: String, _ l: Int) -> MLXArray { w.cached("dn:\(name):\(l)") { 1 + self.p(name, l).asType(.float32) } }

    /// Feed one token; returns the logits [8299] for the next position.
    public func step(_ token: Int) -> [Float] {
        let t = tokens.count
        tokens.append(token)
        let x = (embedding[token].asType(.float32) * Float(Self.dim).squareRoot())
        var lanes = broadcast(x.reshaped([1, Self.dim]), to: [Self.lanes, Self.dim])
        for l in 0..<Self.layers { lanes = laneStep(l, lanes, t) }
        let h = MirageOps.zcrms(mean(lanes, axis: 0), w.norm("stack/final_norm/scale"), out: .float32)
        // Tied head; scores in float32.
        let logits = matmul(h.reshaped([1, Self.dim]), embeddingT.asType(.float32)).reshaped([-1])
        eval(logits)
        return logits.asArray(Float.self)
    }

    /// mHC lane step (`_LaneBody`): read with int8-rounded unit-RMS lanes, run the block, write back with the
    /// Sinkhorn-normalised residual mix. Lanes stay float32 (an accumulator of 4 x 512).
    func laneStep(_ l: Int, _ lanes: MLXArray, _ t: Int) -> MLXArray {
        let lane = l % Self.lanes
        var preOff = [Float](repeating: -4, count: 4), postOff = [Float](repeating: -4, count: 4)
        preOff[lane] = 4; postOff[lane] = 0
        let nx = Self.int8Round(MirageOps.rmsUnit(lanes.reshaped([Self.lanes * Self.dim])))
        func mix(_ name: String) -> MLXArray { matmul(nx.reshaped([1, -1]), w["stack/mhc_phi_" + name][l].asType(.float32)).reshaped([-1]) }
        func a(_ name: String) -> Float { w.scalar("stack/mhc_a_" + name, l) }
        let hPre = sigmoid(a("pre") * mix("pre") + w["stack/mhc_b_pre"][l].asType(.float32) + MLXArray(preOff))
        let u = matmul(hPre.reshaped([1, 4]), lanes).reshaped([Self.dim])
        let y = block(l, u, t) - u
        let hPost = 2 * sigmoid(a("post") * mix("post") + w["stack/mhc_b_post"][l].asType(.float32) + MLXArray(postOff))
        let hRes = Self.sinkhorn(a("res") * mix("res").reshaped([4, 4]) + w["stack/mhc_b_res"][l].asType(.float32))
        return matmul(hRes, lanes) + hPost.reshaped([4, 1]) * y.reshaped([1, Self.dim])
    }

    /// The trained int8 rounding before mHC mixing (QAT `_aq`, engine `mhc_read`): s = max|x|/127,
    /// q = round-half-away(x/s) saturated to [-128, 127], value q*s.
    static func int8Round(_ x: MLXArray) -> MLXArray {
        let a = max(abs(x))
        let s = MLX.where(a .> 0, a * Float(1.0 / 127.0), MLXArray(Float(1)))
        let v = x * (1 / s)
        let q = MLX.clip(sign(v) * floor(abs(v) + 0.5), min: -128, max: 127)
        return q * s
    }

    /// 20 log-domain Sinkhorn iterations (rows then columns), float32.
    static func sinkhorn(_ logits: MLXArray) -> MLXArray {
        var k = logits
        for _ in 0..<20 {
            // swiftlint:disable:next shorthand_operator
            k = k - logSumExp(k, axis: -1, keepDims: true)
            // swiftlint:disable:next shorthand_operator
            k = k - logSumExp(k, axis: -2, keepDims: true)
        }
        return exp(k)
    }

    /// Engram rows for the current position (`engram_indices`): 2 orders x 2 hashes, each a 128-wide row.
    func engram(_ site: Int, _ t: Int) -> MLXArray {
        let table = w["engrams_\(site)/embedding"] // [4, 18432, 128]
        var parts: [MLXArray] = []
        for (oi, order) in Self.orders.enumerated() {
            for h in 0..<Self.hashes {
                let k = oi * Self.hashes + h
                if t >= order - 1 {
                    parts.append(table[k, Self.engramIndex(tokens, order: order, k: k)])
                } else {
                    parts.append(MLXArray.zeros([128], dtype: .float16))
                }
            }
        }
        return concatenated(parts, axis: 0)
    }

    /// FNV-style hash of the last `order` tokens (current first), seeded per table: `acc = 0x9E3779B9 * (k + 1)`,
    /// `acc = (acc ^ tok) * 0x01000193` per token, `acc ^= acc >> 15`, slot = acc mod 18432 (uint32 arithmetic).
    public static func engramIndex(_ history: [Int], order: Int, k: Int) -> Int {
        var acc = UInt32(truncatingIfNeeded: UInt64(0x9E37_79B9) &* UInt64(k + 1))
        for j in 0..<order {
            let tok = j < history.count ? UInt32(truncatingIfNeeded: history[history.count - 1 - j]) : 0
            acc = (acc ^ tok) &* 0x0100_0193
        }
        acc ^= acc >> 15
        return Int(acc % UInt32(slots))
    }

    /// One decoder block on the read-out vector. The residual stream stays float32 (a 512-float accumulator): it reaches
    /// about 2.3e5, beyond FP16; every projection input is a norm output and runs FP16.
    func block(_ l: Int, _ u: MLXArray, _ t: Int) -> MLXArray {
        var x = u.asType(.float32)
        if let site = Self.sites[l] {
            let e = engram(site, t).reshaped([1, Self.dim])
            let ek = matmul(e, w["engrams_\(site)/key_proj/kernel"]).reshaped([Self.dim])
            let ev0 = matmul(e, w["engrams_\(site)/value_proj/kernel"]).reshaped([Self.dim])
            engramValues[site].append(ev0)
            if engramValues[site].count > 10 { engramValues[site].removeFirst() }
            let taps = w["engrams_\(site)/taps"].asType(.float32)
            var ev = MLXArray.zeros([Self.dim], dtype: .float32)
            let history = engramValues[site]
            for j in 0..<4 where t - 3 * j >= 0 {
                // swiftlint:disable:next shorthand_operator
                ev = ev + taps[j] * history[history.count - 1 - 3 * j].asType(.float32)
            }
            let alpha = sigmoid(sum(MirageOps.rmsUnit(x) * MirageOps.rmsUnit(ek)) / Float(Self.dim).squareRoot())
            // swiftlint:disable:next shorthand_operator
            x = x + alpha * ev
        }
        // Self-attention with causal depthwise taps on q, k, v.
        var skip = x
        var h = MirageOps.zcrms(x, n("ZCRMSNorm_0/scale", l)).reshaped([1, Self.dim])
        let pq = matmul(h, p("self_attn/q_proj/kernel", l)).reshaped([-1])
        let pk = matmul(h, p("self_attn/k_proj/kernel", l)).reshaped([-1])
        let pv = matmul(h, p("self_attn/v_proj/kernel", l)).reshaped([-1])
        raw[l].append((pq, pk, pv))
        if raw[l].count > 3 { raw[l].removeFirst() }
        let qt = p("self_attn/q_taps", l).asType(.float32), kt = p("self_attn/k_taps", l).asType(.float32), vt = p("self_attn/v_taps", l).asType(.float32)
        var q = MLXArray.zeros([Self.heads * Self.qk], dtype: .float32)
        var k = MLXArray.zeros([Self.kvHeads * Self.qk], dtype: .float32)
        var v = MLXArray.zeros([Self.kvHeads * Self.vd], dtype: .float32)
        for j in 0..<3 where t - j >= 0 {
            let (a, b, c) = raw[l][raw[l].count - 1 - j]
            // swiftlint:disable:next shorthand_operator
            q = q + qt[j] * a.asType(.float32); k = k + kt[j] * b.asType(.float32); v = v + vt[j] * c.asType(.float32)
        }
        let qn = Self.rope(MirageOps.zcrms(q.reshaped([Self.heads, Self.qk]), n("self_attn/q_norm/scale", l), out: .float32), t)
        let kn = Self.rope(MirageOps.zcrms(k.reshaped([Self.kvHeads, Self.qk]), n("self_attn/k_norm/scale", l), out: .float32), t)
        let kNew = kn.asType(.float16).reshaped([1, Self.kvHeads, 1, Self.qk])
        let vNew = v.asType(.float16).reshaped([1, Self.kvHeads, 1, Self.vd])
        keys[l] = keys[l].map { concatenated([$0, kNew], axis: 2) } ?? kNew
        values[l] = values[l].map { concatenated([$0, vNew], axis: 2) } ?? vNew
        var o = MLXFast.scaledDotProductAttention(
            queries: qn.asType(.float16).reshaped([1, Self.heads, 1, Self.qk]), keys: keys[l]!, values: values[l]!,
            scale: 1 / Float(Self.qk).squareRoot(), mask: nil
        ).reshaped([1, Self.heads * Self.vd])
        o = matmul(o * sigmoid(matmul(h, p("self_attn/gate_proj/kernel", l))), p("self_attn/out_proj/kernel", l))
        x = skip + MirageOps.zcrms(o, n("post_attn_norm/scale", l), out: .float32).reshaped([Self.dim]) * gates[l]
        // Cross-attention to the memory (no positions, no mask).
        skip = x
        h = MirageOps.zcrms(x, n("cross_norm/scale", l)).reshaped([1, Self.dim])
        let cq = MirageOps.zcrms(matmul(h, p("cross_attn/q_proj/kernel", l)).reshaped([Self.heads, Self.qk]), n("cross_attn/q_norm/scale", l))
        var co = MLXFast.scaledDotProductAttention(
            queries: cq.reshaped([1, Self.heads, 1, Self.qk]), keys: crossK[l], values: crossV[l], scale: 1 / Float(Self.qk).squareRoot(), mask: nil
        ).reshaped([1, Self.heads * Self.vd])
        co = matmul(co * sigmoid(matmul(h, p("cross_attn/gate_proj/kernel", l))), p("cross_attn/out_proj/kernel", l))
        x = skip + MirageOps.zcrms(co, n("post_cross_norm/scale", l), out: .float32).reshaped([Self.dim]) * crossGates[l]
        // Hadamard MLP.
        return x + hadamard(MirageOps.zcrms(x, n("pre_hada_norm/scale", l), out: .float32), l)
    }

    /// `HadamardMLP`: three Kronecker-factored (16 x 32) maps with permutations, conditioned by a rank-8 softmax.
    /// Float32 throughout: its weights are a few kilobytes and its maps reach about 4.7e4, near FP16's limit.
    func hadamard(_ x: MLXArray, _ l: Int) -> MLXArray {
        func g(_ name: String) -> MLXArray { w.cached("h32:\(name):\(l)") { self.p("hadamard_mlp/" + name, l).asType(.float32) } }
        func kron(_ z: MLXArray, _ a: String, _ b: String) -> MLXArray {
            matmul(matmul(g(a).transposed(), z.reshaped([16, 32])), g(b)).reshaped([Self.dim])
        }
        let cond = 1 + matmul(softmax(matmul(x.reshaped([1, Self.dim]), g("cond_v")), axis: -1), g("cond_u")).reshaped([Self.dim])
        var z = take(kron(g("d1") * x, "w1a", "w1b"), w.permutation1)
        z = take(kron(silu(g("d2") * cond * z + g("b2")), "w2a", "w2b"), w.permutation2)
        z = kron(g("d3") * z, "w3a", "w3b")
        return g("d4") * z
    }

    /// Rotate-half RoPE on 48-d heads, theta 1e5, at absolute position t. x [h, 48] float32.
    static func rope(_ x: MLXArray, _ t: Int) -> MLXArray {
        var c = [Float](repeating: 0, count: 24), s = [Float](repeating: 0, count: 24)
        for i in 0..<24 {
            let f = Float(1) / Foundation.pow(Float(100000), Float(2 * i) / Float(48))
            let a = Float(t) * f
            c[i] = Foundation.cos(a); s[i] = Foundation.sin(a)
        }
        let cos = MLXArray(c, [1, 24]), sin = MLXArray(s, [1, 24])
        let a = x[0..., 0..<24], b = x[0..., 24..<48]
        return concatenated([a * cos - b * sin, b * cos + a * sin], axis: -1)
    }
}
