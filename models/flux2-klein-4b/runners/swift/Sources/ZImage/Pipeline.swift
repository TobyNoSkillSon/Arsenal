// SPDX-License-Identifier: MIT
// Text to image for Z-Image Turbo and NitroFusion 2 (diffusers ZImagePipeline with guidance 0): Qwen3-4B prompt
// features, seeded Gaussian latents [16, H/8, W/8] held in float32, Euler steps on the shifted flow schedule
// (x += (σ_{i+1} − σ_i) · v in float32, v the transformer's negated output in BF16), then the FLUX.1 VAE decoder.
// NitroFusion 2 additionally scales its de-distillation LoRA per step (0.5 on the first of two steps, then off).
import Flux2Klein
import Flux3Klein
import Foundation
import MLX
import MLXRandom
import Tokenizers

public struct ZImageOutput {
    public let pixels: [UInt8] // RGB8, row-major
    public let width: Int, height: Int
    public let latents: MLXArray // final float32 state [16, H/8, W/8]
}

public final class ZImagePipeline {
    public let variant: ZImageVariant
    public let transformer: ZImageTransformer
    public let textEncoder: ZImageTextEncoder
    public let tokenizer: (any Tokenizer)?
    public let vae: ZImageVAE
    public let adapters: [ZImageLoRA]
    public let dtype: DType

    public init(
        variant: ZImageVariant, transformer: ZImageTransformer, textEncoder: ZImageTextEncoder, tokenizer: (any Tokenizer)?, vae: ZImageVAE,
        adapters: [ZImageLoRA] = [], dtype: DType = .bfloat16
    ) {
        self.variant = variant; self.transformer = transformer; self.textEncoder = textEncoder; self.tokenizer = tokenizer
        self.vae = vae; self.adapters = adapters; self.dtype = dtype
    }

    /// Loads the release in BF16: the transformer (and NitroFusion 2's LoRA) from `snapshot`, the text encoder and
    /// tokenizer from `textEncoder`, the VAE from `vae` (the shared assets' directories).
    public static func load(variant: ZImageVariant, snapshot: URL, textEncoder: URL, vae: URL, cancelled: () -> Bool = { false }) throws -> ZImagePipeline {
        let required =
            ZImageWeights.transformerFiles.map { snapshot.appendingPathComponent($0) }
            + (variant == .nitroFusion2 ? [snapshot.appendingPathComponent(ZImageWeights.loraFile)] : [])
            + ZImageWeights.textEncoderFiles.map { textEncoder.appendingPathComponent($0) } + ZImageWeights.vaeFiles.map { vae.appendingPathComponent($0) }
        if let missing = required.first(where: { !FileManager.default.fileExists(atPath: $0.path) }) {
            throw ZImageError("The local weights are incomplete: \(missing.lastPathComponent); run Get again.", missingWeights: true)
        }
        let tokenizer = try KleinTextEncoder.tokenizer(directory: textEncoder.appendingPathComponent("tokenizer"))
        let text = try ZImageWeights.textEncoder(directory: textEncoder.appendingPathComponent("text_encoder"))
        if cancelled() { throw CancellationError() }
        let transformer = try ZImageWeights.transformer(directory: snapshot.appendingPathComponent("transformer"))
        let adapters = variant == .nitroFusion2 ? try ZImageWeights.attachLoRA(file: snapshot.appendingPathComponent(ZImageWeights.loraFile), to: transformer) : []
        if cancelled() { throw CancellationError() }
        let decoder = try ZImageWeights.vae(directory: vae.appendingPathComponent("vae"))
        return ZImagePipeline(variant: variant, transformer: transformer, textEncoder: text, tokenizer: tokenizer, vae: decoder, adapters: adapters)
    }

    /// Seeded noise: normal(key(seed)) in float32 [16, H/8, W/8] (the float32 latent state diffusers keeps).
    public static func noise(seed: UInt64, height: Int, width: Int) -> MLXArray {
        MLXRandom.normal([16, height / 8, width / 8], dtype: .float32, key: MLXRandom.key(seed))
    }

    /// Prompt → features [L, 2560] (real tokens only, at most 512).
    public func encode(_ prompt: String) throws -> MLXArray {
        guard let tokenizer else { throw ZImageError("This pipeline has no tokenizer.") }
        let ids = ZImagePrompt.tokenize(prompt, tokenizer: tokenizer)
        let features = textEncoder(MLXArray(ids.map(Int32.init), [1, ids.count]))
        eval(features)
        return features
    }

    /// Sets every adapter's scale (NitroFusion 2's de-distillation LoRA); a no-op without adapters.
    public func setLoRA(_ scale: Float) { for a in adapters { a.scale = scale } }

    /// Denoises `noise` (float32 state) over `steps`; `step(i, n)` runs after each step and may throw.
    public func denoise(noise: MLXArray, caption: MLXArray, steps: Int, step: (Int, Int) throws -> Void = { _, _ in }) rethrows -> MLXArray {
        let sigmas = ZImageSchedule.sigmas(steps: steps, shift: variant.shift(steps: steps))
        let scales = variant.loraScales(steps: steps)
        let rope = ZImageRopeTables(gridH: noise.dim(1) / 2, gridW: noise.dim(2) / 2, captionLength: caption.dim(0), config: transformer.config)
        defer { setLoRA(0) }
        var x = noise
        for i in 0..<steps {
            setLoRA(adapters.isEmpty ? 0 : scales[i])
            let v = transformer(x, t: ZImageSchedule.time(sigmas[i]), caption: caption, rope: rope)
            x += MLXArray(sigmas[i + 1] - sigmas[i]) * v.asType(.float32)
            eval(x)
            try step(i + 1, steps)
        }
        return x
    }

    /// Final state → NHWC image [1, H, W, 3] in [-1, 1], in the pipeline's dtype.
    public func decode(_ latents: MLXArray) -> MLXArray {
        let image = vae.decode(latents, dtype: dtype)
        eval(image)
        return image
    }

    /// One prompt's features are kept, so the images of one request (n > 1) encode it once.
    private var promptCache: (prompt: String, features: MLXArray)?

    public func generate(prompt: String, width: Int, height: Int, steps: Int, seed: UInt64, step: (Int, Int) throws -> Void = { _, _ in }) throws -> ZImageOutput {
        try ZImageCanvas.check(width: width, height: height)
        guard variant.steps.contains(steps) else {
            throw ZImageError("\(variant.title) takes \(variant.steps.lowerBound) to \(variant.steps.upperBound) steps.")
        }
        let caption: MLXArray
        if let cached = promptCache, cached.prompt == prompt {
            caption = cached.features
        } else {
            caption = try encode(prompt); promptCache = (prompt, caption)
        }
        let latents = try denoise(noise: Self.noise(seed: seed, height: height, width: width), caption: caption, steps: steps, step: step)
        let image = decode(latents)
        guard all(isFinite(image)).item(Bool.self) else { throw ZImageError("Image generation produced nonfinite values; no image was written.") }
        return ZImageOutput(pixels: Flux3Pipeline.pixels(image), width: width, height: height, latents: latents)
    }
}
