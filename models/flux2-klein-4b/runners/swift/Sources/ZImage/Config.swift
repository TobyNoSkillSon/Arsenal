// SPDX-License-Identifier: MIT
// Z-Image Turbo (Tongyi-MAI, Apache-2.0) and NitroFusion 2 (its 1–2 step distillation, a drop-in transformer) for
// Arsenal: a 6B single-stream DiT over Qwen3-4B prompt features (hidden_states[-2]) and the FLUX.1 16-channel VAE.
// Ported from mflux (src/mflux/models/z_image) and checked against it and diffusers' ZImagePipeline; see
// models/z-image-turbo/log/001-port.md. Host-side pieces here (configuration, schedules, positions, RoPE tables) are
// pure Swift, so they are unit-tested without a GPU.
import Foundation

public struct ZImageError: LocalizedError, Sendable {
    public let message: String
    /// True only when snapshot or asset files are absent (the worker answers missing_weights; Get fixes it).
    public let missingWeights: Bool
    public init(_ message: String, missingWeights: Bool = false) { self.message = message; self.missingWeights = missingWeights }
    public var errorDescription: String? { message }
}

/// The DiT's dimensions (diffusers `ZImageTransformer2DModel` config of the release). `inferred(from:)` reads them from
/// the checkpoint's tensor shapes and checks the rest against the release's values.
public struct ZImageTransformerConfig: Sendable, Equatable {
    public var dim = 3840, heads = 30, layers = 30, refinerLayers = 2
    public var inChannels = 16, patch = 2
    public var capFeatures = 2560
    public var hidden = 10240 // int(dim / 3 · 8)
    public var adaLN = 256 // min(dim, 256)
    public var timestepMid = 1024
    public var axes = [32, 48, 48]
    public var ropeTheta: Double = 256
    public var tScale: Float = 1000
    public var normEps: Float = 1e-5
    public var headDim: Int { dim / heads }
    /// Features per image token: 2 × 2 patch × 16 channels.
    public var patchFeatures: Int { patch * patch * inChannels }
    public init() {}

    /// Dimensions from checkpoint shapes (diffusers names).
    public static func inferred(from shapes: [String: [Int]]) throws -> ZImageTransformerConfig {
        func shape(_ key: String) throws -> [Int] {
            guard let s = shapes[key] else { throw ZImageError("The transformer checkpoint has no \(key).") }
            return s
        }
        var c = ZImageTransformerConfig()
        let x = try shape("all_x_embedder.2-1.weight"), cap = try shape("cap_embedder.1.weight"), qn = try shape("layers.0.attention.norm_q.weight")
        let ff = try shape("layers.0.feed_forward.w1.weight"), ada = try shape("layers.0.adaLN_modulation.0.weight"), t = try shape("t_embedder.mlp.0.weight")
        guard x.count == 2, cap.count == 2, qn.count == 1, ff.count == 2, ada.count == 2, t.count == 2 else {
            throw ZImageError("The transformer checkpoint has unexpected tensor ranks.")
        }
        c.dim = x[0]; c.capFeatures = cap[1]; c.hidden = ff[0]; c.adaLN = ada[1]; c.timestepMid = t[0]
        guard qn[0] > 0, c.dim % qn[0] == 0 else { throw ZImageError("The transformer head size \(qn[0]) does not divide its width \(c.dim).") }
        c.heads = c.dim / qn[0]
        guard x[1] == c.patchFeatures, ada[0] == 4 * c.dim, t[1] == 256 else {
            throw ZImageError("This transformer is not Z-Image's: patch embedding \(x[1]), modulation \(ada[0]), time input \(t[1]).")
        }
        guard c.axes.reduce(0, +) == c.headDim else { throw ZImageError("RoPE axes \(c.axes) do not cover the head size \(c.headDim).") }
        func count(_ prefix: String) -> Int {
            Set(shapes.keys.compactMap { key -> Int? in key.hasPrefix(prefix) ? Int(key.dropFirst(prefix.count).prefix { $0 != "." }) : nil }).count
        }
        c.layers = count("layers."); c.refinerLayers = count("noise_refiner.")
        guard c.layers > 0, c.refinerLayers > 0, count("context_refiner.") == c.refinerLayers else {
            throw ZImageError("The transformer checkpoint's block counts disagree.")
        }
        return c
    }
}

/// Which release a folder serves: the 8-step Turbo, or NitroFusion 2 (1–4 steps, the de-distillation LoRA on early steps).
public enum ZImageVariant: String, Sendable, CaseIterable {
    case turbo = "z-image-turbo"
    case nitroFusion2 = "nitrofusion2"

    public var defaultSteps: Int { self == .turbo ? 8 : 2 }
    public var steps: ClosedRange<Int> { self == .turbo ? 1...50 : 1...4 }
    public var title: String { self == .turbo ? "Z-Image Turbo" : "NitroFusion 2" }

    /// Flow shift of the diffusers FlowMatchEulerDiscreteScheduler: the release's 3.0 for Turbo; NitroFusion 2's
    /// inference.py `SHIFT = {1: 3.0, 2: 6.0, 3: 8.0, 4: 9.0}`.
    public func shift(steps: Int) -> Float {
        switch self {
        case .turbo: return 3
        case .nitroFusion2: return [1: 3, 2: 6, 3: 8, 4: 9][steps] ?? 9
        }
    }

    /// The de-distillation LoRA's scale on each step (NitroFusion 2's inference.py `LORA_SCALES`); none for Turbo.
    public func loraScales(steps: Int) -> [Float] {
        switch self {
        case .turbo: return Array(repeating: 0, count: steps)
        case .nitroFusion2:
            let table: [Int: [Float]] = [1: [0], 2: [0.5, 0], 3: [0.5, 0.6, 0], 4: [0.5, 0.6, 0.7, 0]]
            return table[steps] ?? Array(repeating: 0, count: steps)
        }
    }
}

public enum ZImageSchedule {
    /// σ_i = shift·s / (1 + (shift − 1)·s) for s = 1 − i/N (diffusers `get_default_z_image_sigmas` = linspace(1, 1/N, N),
    /// NitroFusion 2's `1 − i/steps`), in float32 as numpy computes it, then the terminal 0. N + 1 values.
    public static func sigmas(steps: Int, shift: Float) -> [Float] {
        precondition(steps >= 1)
        return (0..<steps).map { i in
            let s = Float(1.0 - Double(i) / Double(steps))
            return shift * s / (1 + (shift - 1) * s)
        } + [0]
    }

    /// The model's time input for σ: diffusers' (1000 − σ·1000) / 1000 in float32 (the transformer scales it by 1000).
    public static func time(_ sigma: Float) -> Float { (1000 - sigma * 1000) / 1000 }
}

public enum ZImagePositions {
    /// Captions and images are padded to multiples of 32 tokens.
    public static let multiple = 32
    public static func padded(_ n: Int) -> Int { n + (multiple - n % multiple) % multiple }

    /// (axis 0, row, column) per caption token: (1 + i, 0, 0) over the padded caption.
    public static func captionIDs(_ count: Int) -> [[Int]] { (0..<padded(count)).map { [1 + $0, 0, 0] } }

    /// (cap + 1, r, c) per image token, row-major over a gridH × gridW token grid, then (0, 0, 0) for padding.
    public static func imageIDs(gridH: Int, gridW: Int, captionPadded: Int) -> [[Int]] {
        var ids: [[Int]] = []; ids.reserveCapacity(padded(gridH * gridW))
        for r in 0..<gridH { for c in 0..<gridW { ids.append([captionPadded + 1, r, c]) } }
        return ids + Array(repeating: [0, 0, 0], count: padded(gridH * gridW) - gridH * gridW)
    }
}

public enum ZImageRope {
    /// cos and sin tables [N, Σ axes / 2]: angles p · θ^(−2k/d) in float64 on the host (diffusers'
    /// `precompute_freqs_cis`), stored as float32. Axis a covers columns [Σ_{<a} d/2, Σ_{≤a} d/2).
    public static func tables(_ ids: [[Int]], axes: [Int], theta: Double) -> (cos: [Float], sin: [Float]) {
        let half = axes.reduce(0, +) / 2
        let omegas = axes.map { d in stride(from: 0, to: d, by: 2).map { 1.0 / Foundation.pow(theta, Double($0) / Double(d)) } }
        var cos = [Float](repeating: 0, count: ids.count * half), sin = cos
        for (n, id) in ids.enumerated() {
            var column = n * half
            for (axis, omega) in omegas.enumerated() {
                let p = Double(id[axis])
                for w in omega {
                    // diffusers: outer(p, w) in float64, then .float() before polar.
                    let angle = Float(p * w)
                    cos[column] = Foundation.cos(angle); sin[column] = Foundation.sin(angle); column += 1
                }
            }
        }
        return (cos, sin)
    }
}

public enum ZImageCanvas {
    public static let multiple = 16
    public static let minSide = 256, maxSide = 2048
    public static let maxPixels = 2048 * 2048

    /// Width and height must be multiples of 16 from 256 to 2048 (the VAE's 8× and the 2 × 2 patch).
    public static func check(width: Int, height: Int) throws {
        guard width % multiple == 0, height % multiple == 0, (minSide...maxSide).contains(width), (minSide...maxSide).contains(height) else {
            throw ZImageError("Width and height must be multiples of 16 from \(minSide) to \(maxSide).")
        }
    }
}
