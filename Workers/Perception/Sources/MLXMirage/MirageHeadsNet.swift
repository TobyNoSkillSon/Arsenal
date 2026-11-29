// SPDX-License-Identifier: MIT
import Foundation
import MLX
import MLXNN

/// The neural parts of Mirage's heads (`vision_dense`, `mask_prototypes`, `mask_coefficients`, `read_logits`,
/// `vision_slot`). Peak picking, crops, CTC and cell selection are exact CPU code (`MirageGrid`).
public struct MirageHeadsNet {
    let w: MirageWeights
    public init(_ weights: MirageWeights) { w = weights }

    public struct Dense {
        /// Dense head output [64*64*10] float32, row-major cells (channel 0 object heat logit, 1 text heat logit, 2-9 sizes/offsets).
        public let out: [Float]
        /// Shared features [64, 64, 128] FP16 (Engine+0x1ba8).
        public let feat: MLXArray
    }

    func block(_ x: MLXArray, norm: String, dw: String, pw: String) -> MLXArray {
        let t = MirageOps.depthwise(silu(MirageOps.zcrms(x, w.norm(norm))).expandedDimensions(axis: 0), w.depthwise(dw)).squeezed(axis: 0)
        return x + matmul(t, w[pw])
    }

    /// `vision_dense`: top tokens [256, 512], stage3 [32,32,256], stage2 [64,64,128]; content size on the canvas.
    public func dense(top: MLXArray, stage2: MLXArray, stage3: MLXArray, newWidth: Int, newHeight: Int) -> Dense {
        func inside(_ side: Int) -> MLXArray {
            let step = 512 / side
            return MirageOps.gridMask(side, validRows: (newHeight + step - 1) / step, validCols: (newWidth + step - 1) / step)
        }
        let coarse = matmul(top.reshaped([16, 16, 512]), w["dense/coarse/kernel"])
        let ins32 = inside(32), ins64 = inside(64)
        var mid = (matmul(stage3, w["dense/mid/kernel"]) + MirageOps.up2(coarse)) * ins32
        mid = block(mid, norm: "dense/neck_norm/scale", dw: "dense/neck_dw", pw: "dense/neck_pw/kernel") * ins32
        var fine = (matmul(stage2, w["dense/fine/kernel"]) + MirageOps.up2(mid)) * ins64
        for j in 0..<3 { fine = block(fine, norm: "dense/block_norm_\(j)/scale", dw: "dense/dw_\(j)", pw: "dense/pw_\(j)/kernel") * ins64 }
        let feat = silu(MirageOps.zcrms(fine, w.norm("dense/final_norm/scale")))
        // The 10-channel output and everything picked from it stay float32 (peaks compare heats for equality).
        let raw = matmul(feat.asType(.float32), w["dense/out/kernel"].asType(.float32)) + w["dense/bias"].asType(.float32)
        var outside = [Float](repeating: 0, count: 10); outside[0] = -10000; outside[1] = -10000
        let out = MLX.where(ins64 .> 0, raw, MLXArray(outside, [1, 1, 10]))
        eval(out, feat)
        return Dense(out: out.reshaped([-1]).asArray(Float.self), feat: feat)
    }

    func branch(_ kind: String, _ x: MLXArray, _ valid: MLXArray) -> MLXArray {
        var x = x
        for j in 0..<2 {
            let t = MirageOps.depthwise(silu(MirageOps.zcrms(x, w.norm("dense/\(kind)_norm_\(j)/scale"))), w.depthwise("dense/\(kind)_dw_\(j)"))
            x = (x + matmul(t, w["dense/\(kind)_pw_\(j)/kernel"])) * valid
        }
        let head = kind == "proto" ? "dense/protos/kernel" : "dense/coef/kernel"
        return matmul(silu(MirageOps.zcrms(x, w.norm("dense/\(kind)_final_norm/scale"))), w[head])
    }

    /// `mask_prototypes`: [128*128, 32] from stage1 [128,128,64] and feat [64,64,128].
    public func prototypes(stage1: MLXArray, feat: MLXArray, newWidth: Int, newHeight: Int) -> MLXArray {
        let valid = MirageOps.gridMask(128, validRows: (newHeight + 3) / 4, validCols: (newWidth + 3) / 4)
        let x = (matmul(stage1, w["dense/edge/kernel"]) + MirageOps.up2(feat)) * valid
        return branch("proto", x.expandedDimensions(axis: 0), valid.expandedDimensions(axis: 0)).reshaped([128 * 128, 32])
    }

    /// `mask_coefficients` for several boxes at once: `cells[k]` lists the 25 feat cell indices of box k's 5x5 patch
    /// (row-major, -1 where outside the grid or content). Returns [n, 32].
    public func coefficients(feat: MLXArray, cells: [[Int]]) -> MLXArray {
        let n = cells.count
        let flat = concatenated([feat.reshaped([4096, 128]), MLXArray.zeros([1, 128], dtype: .float16)], axis: 0)
        let index = MLXArray(cells.flatMap { $0.map { Int32($0 < 0 ? 4096 : $0) } }, [n * 25])
        let valid = MLXArray(cells.flatMap { $0.map { Float16($0 < 0 ? 0 : 1) } }, [n, 5, 5, 1])
        let patch = take(flat, index, axis: 0).reshaped([n, 5, 5, 128])
        return branch("coef", patch, valid)[0..., 2, 2]
    }

    /// Mask probabilities for every 128x128 cell and every box: sigmoid(protos . coef), [n][16384] float32.
    public func masks(prototypes: MLXArray, coefficients: MLXArray) -> [[Float]] {
        let p = sigmoid(matmul(prototypes.asType(.float32), coefficients.asType(.float32).transposed())) // [16384, n]
        let t = p.transposed(); eval(t)
        let flat = t.asArray(Float.self), n = coefficients.dim(0)
        return (0..<n).map { Array(flat[($0 * 16384)..<(($0 + 1) * 16384)]) }
    }

    /// Builds the reader's float32 weight copies (one blank window through the reader).
    func prepareReader() { _ = readLogits(windows: [UInt8](repeating: 127, count: 48 * 320 * 3), count: 1) }

    /// `read_logits` on reader windows [n * 48 * 320 * 3] bytes -> [n][80 * 307] float32.
    public func readLogits(windows: [UInt8], count n: Int) -> [[Float]] {
        guard n > 0 else { return [] }
        // The reader runs in float32: its activations reach about 1.4e8 (the gated time blocks), far beyond FP16, and its
        // weights are about 2M parameters, read here as float32 copies.
        func f32(_ key: String, _ make: () -> MLXArray) -> MLXArray { w.cached("r32:" + key) { make().asType(.float32) } }
        func dense(_ key: String) -> MLXArray { f32(key) { w[key] } }
        func conv(_ key: String) -> MLXArray { f32("conv:" + key) { w.conv(key) } }
        let v = MLXArray(windows, [n, 48, 320, 3]).asType(.float32) * Float(2.0 / 255.0) - 1
        var x = MirageOps.zcrms(conv2d(v, conv("reader/w0"), stride: 2, padding: 1), w.norm("reader/stage_norm_0/scale"), out: .float32)
        let strides = [2, 1, 1]
        for k in 1...3 {
            x = MirageOps.depthwise(silu(x), conv("reader/dw_\(k - 1)"), stride: [2, strides[k - 1]])
            x = MirageOps.zcrms(matmul(x, dense("reader/pw_\(k - 1)/kernel")), w.norm("reader/stage_norm_\(k)/scale"), out: .float32)
        }
        var seq = mean(silu(x), axis: 1) // [n, 80, 384]
        for k in 0..<4 {
            let t = MirageOps.zcrms(seq, w.norm("reader/norm_\(k)/scale"), out: .float32).expandedDimensions(axis: 1) // [n, 1, 80, 384]
            let mixed = conv2d(t, conv("reader/mix_\(k)"), stride: 1, padding: [0, 2], groups: 384).squeezed(axis: 1)
            let u = matmul(mixed, dense("reader/up_\(k)/kernel"))
            let g = u[.ellipsis, 0..<384] * silu(u[.ellipsis, 384..<768])
            // swiftlint:disable:next shorthand_operator
            seq = seq + matmul(g, dense("reader/down_\(k)/kernel"))
        }
        let logits = matmul(MirageOps.zcrms(seq, w.norm("reader/final_norm/scale"), out: .float32), dense("reader/out/kernel")) + dense("reader/out/bias")
        eval(logits)
        let flat = logits.reshaped([-1]).asArray(Float.self), size = 80 * 307
        return (0..<n).map { Array(flat[($0 * size)..<(($0 + 1) * size)]) }
    }

    /// `vision_slot` rows: pooling weights [n, 256] (1/count on the pooled top cells), centre feat cell per box,
    /// fourier features [n, 64], embedding row ids. Returns [n, 512] FP16 memory rows.
    public func slots(top: MLXArray, feat: MLXArray, pooling: [Float], centres: [Int], fourier: [Float], ids: [Int]) -> MLXArray {
        let n = centres.count
        guard n > 0 else { return MLXArray.zeros([0, 512], dtype: .float16) }
        let pooled = matmul(MLXArray(pooling, [n, 256]), top.asType(.float32)).asType(.float16)
        let pooledProj = matmul(pooled, w["slot_pool/kernel"])
        let centre = take(feat.reshaped([4096, 128]), MLXArray(centres.map(Int32.init)), axis: 0)
        let f = concatenated([centre, MLXArray(fourier, [n, 64]).asType(.float16)], axis: 1)
        let h = matmul(f, w["slot_proj/kernel"]) + pooledProj
        let emb = take(w["embedding/embedding"], MLXArray(ids.map(Int32.init)), axis: 0).asType(.float32) * Float(512).squareRoot()
        return (MirageOps.zcrms(h, w.norm("slot_norm/scale"), out: .float32) + emb).asType(.float16)
    }
}
