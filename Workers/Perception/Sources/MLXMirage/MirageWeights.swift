// SPDX-License-Identifier: MIT
import Foundation
import MLX

/// Mirage's FP16 checkpoint (`mirage.safetensors` cast at Get, names exactly as Cactus Compute ships them, flax
/// layouts: dense kernels [in, out], convolutions [kh, kw, in, out]) plus the engine tables Get extracted from
/// `mirage.cact` into `mirage-tables.safetensors` (tokenizer dump, OCR character table, Hadamard-MLP permutations).
public final class MirageWeights {
    public static let checkpoint = "mirage.safetensors"
    public static let tables = "mirage-tables.safetensors"
    /// Training-only tensors the engine never reads (absent from the maker's own `.cact` export).
    public static func trainingOnly(_ key: String) -> Bool {
        key.hasPrefix("mtp_") || key.hasPrefix("name_head/")
    }

    /// Every learned tensor, FP16, as stored.
    public let raw: [String: MLXArray]
    public let tokenizer: Data
    public let characters: [Int]
    public let permutation1: MLXArray, permutation2: MLXArray
    private var cache: [String: MLXArray] = [:]

    public init(raw: [String: MLXArray], tables: [String: MLXArray]) throws {
        self.raw = raw
        guard let tok = tables["tokenizer"], let chars = tables["characters"], let p1 = tables["hadamard_p1"], let p2 = tables["hadamard_p2"] else {
            throw MirageError("Mirage tables are missing the tokenizer, character table or permutations.")
        }
        tokenizer = Data(tok.asArray(UInt8.self))
        characters = chars.asArray(Int32.self).map(Int.init)
        permutation1 = p1.asType(.int32); permutation2 = p2.asType(.int32)
        guard characters.count == 306, permutation1.size == 512, permutation2.size == 512 else { throw MirageError("Mirage tables have unexpected sizes.") }
        for key in Self.required where raw[key] == nil { throw MirageError("Mirage checkpoint lacks \(key).") }
    }

    public convenience init(directory: URL) throws {
        let raw = try loadArrays(url: directory.appendingPathComponent(Self.checkpoint)).filter { !Self.trainingOnly($0.key) }
        let tables = try loadArrays(url: directory.appendingPathComponent(Self.tables))
        try self.init(raw: raw.mapValues { $0.dtype == .float16 ? $0 : $0.asType(.float16) }, tables: tables)
    }

    static let required = [
        "stem/w0", "registers", "level_gates", "enc_norm/scale", "dense/out/kernel", "reader/out/kernel", "embedding/embedding",
        "stack/final_norm/scale", "slot_proj/kernel", "pe_gate"
    ]

    public subscript(_ key: String) -> MLXArray {
        guard let value = raw[key] else { preconditionFailure("Mirage weight \(key) is missing") }
        return value
    }

    /// Bytes of the derived matrices built from the weights (HConvGLU folds, float32 reader copies, norm scales, ...).
    public var cachedBytes: Int { cache.values.reduce(0) { $0 + $1.nbytes } }

    /// Builds every derived matrix once, at Load, so the first request pays nothing and `cachedBytes` is complete.
    public func prepare() {
        for b in 0..<16 { _ = hconv("body_\(b)/") }
        for i in 0..<12 { _ = hconv("top_\(i)/") }
        MirageHeadsNet(self).prepareReader()
        _ = cached("embT") { self["embedding/embedding"].transposed() }
    }

    func cached(_ key: String, _ make: () -> MLXArray) -> MLXArray {
        if let value = cache[key] { return value }
        let value = make(); eval(value); cache[key] = value; return value
    }

    /// (1 + scale) of a zero-centred RMS norm, kept as a small FP32 vector so the norm runs in float32.
    func norm(_ key: String) -> MLXArray { cached("norm:" + key) { 1 + self[key].asType(.float32) } }
    /// Flax dense conv [kh, kw, in, out] -> MLX [out, kh, kw, in].
    func conv(_ key: String) -> MLXArray { cached("conv:" + key) { self[key].transposed(3, 0, 1, 2) } }
    /// Flax depthwise [kh, kw, 1, C] -> MLX grouped [C, kh, kw, 1].
    func depthwise(_ key: String) -> MLXArray { cached("dw:" + key) { self[key].transposed(3, 0, 1, 2) } }
    /// A scalar gate logit as a Float.
    func scalar(_ key: String, _ index: Int? = nil) -> Float {
        let value = self[key].asType(.float32)
        return index.map { value[$0].item(Float.self) } ?? value.reshaped([-1])[0].item(Float.self)
    }

    /// The HConvGLU of one block as three dense 512x512 maps. The engine computes, per token,
    /// `z = Wal xn`, `g = band(gate) z + bias`, `v = band(value) z`, `y = Wal band(out) (gelu(g) v)` with `Wal` the
    /// orthonormal sequency-ordered Walsh matrix and `band(w)` the position-dependent 65-tap channel filter
    /// (`out[c] = sum_j w[c, j] in[c - 32 + j]`). As row vectors: `g = xn (Wal B_g)`, `y = h (B_o Wal)`, so the
    /// products are formed once here in float32 and stored FP16.
    func hconv(_ prefix: String) -> (gate: MLXArray, value: MLXArray, out: MLXArray, bias: MLXArray) {
        let walsh = Self.walsh
        func band(_ key: String) -> MLXArray {
            // B[i, c] = w[c, i - c + 32] for |i - c| <= 32: the input-channel x output-channel matrix.
            let w = self[key].asType(.float32) // [512, 65]
            let c = MLXArray(0..<512).reshaped([1, 512]), i = MLXArray(0..<512).reshaped([512, 1])
            let j = i - c + 32
            let inside = (j .>= 0) .&& (j .<= 64)
            let gathered = takeAlong(w.transposed(), MLX.clip(j, min: 0, max: 64), axis: 0) // w.T [65, 512] picked at (j, c)
            return MLX.where(inside, gathered, MLXArray(Float(0)))
        }
        let gate = cached("hg:" + prefix) { matmul(walsh, band(prefix + "hconv/gate_conv")).asType(.float16) }
        let value = cached("hv:" + prefix) { matmul(walsh, band(prefix + "hconv/value_conv")).asType(.float16) }
        let out = cached("ho:" + prefix) { matmul(band(prefix + "hconv/out_conv"), walsh).asType(.float16) }
        return (gate, value, out, self[prefix + "hconv/gate_bias"])
    }

    /// Orthonormal 512x512 Walsh matrix in sequency order, built with the engine's ping-pong butterflies
    /// (`vision_hconv_tile`): pair k of a block writes (a+b, a-b) for even k and (a-b, a+b) for odd k.
    static let walsh: MLXArray = {
        let n = 512
        var src = [Double](repeating: 0, count: n * n)
        for i in 0..<n { src[i * n + i] = 1 }
        var h = 1
        while h < n {
            var dst = [Double](repeating: 0, count: n * n)
            for base in stride(from: 0, to: n, by: 2 * h) {
                for k in 0..<h {
                    let a = base + k, b = base + h + k
                    let even = k % 2 == 0
                    for col in 0..<n {
                        let x = src[a * n + col], y = src[b * n + col]
                        dst[(base + 2 * k) * n + col] = even ? x + y : x - y
                        dst[(base + 2 * k + 1) * n + col] = even ? x - y : x + y
                    }
                }
            }
            src = dst; h *= 2
        }
        let scale = 1 / Double(n).squareRoot()
        return MLXArray(src.map { Float($0 * scale) }, [n, n])
    }()
}
