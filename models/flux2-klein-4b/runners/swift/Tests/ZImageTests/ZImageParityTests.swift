// SPDX-License-Identifier: MIT
// Opt-in real-weight parity per component (`scripts/test.sh --heavy --filter ZImage`, through scripts/mlock gpulock),
// against references captured once by lab/scripts/capture_ref.py: transformers' Qwen3 on MPS in BF16 for the text
// encoder (the maker's diffusers path), mflux in BF16 for the DiT (one step at two times, Turbo and NitroFusion 2 with
// and without its LoRA) and the VAE decode. Paths come from the environment, so nothing large is tracked:
//   ZIMAGE_CAPTURES  te, dit-turbo-dorder, dit-nf2-dorder, dit-nf2-lora-dorder, dit-turbo-step2, dit-nf2-step2, vae (.safetensors)
//   ZIMAGE_TURBO     Z-Image Turbo snapshot (transformer/)       ZIMAGE_NF2  NitroFusion 2 snapshot (transformer/, LoRA)
//   ZIMAGE_TE        text-encoder asset (text_encoder/, tokenizer/)   ZIMAGE_VAE  VAE asset (vae/)
// Optional ZIMAGE_PARITY_OUT appends one JSON line per comparison.
import Flux2Klein
import Foundation
import MLX
import Testing
@testable import ZImage

extension Trait where Self == ConditionTrait {
    static var zImageHeavy: Self {
        .enabled(if: ProcessInfo.processInfo.environment["ARSENAL_HEAVY_TESTS"] == "1" && ProcessInfo.processInfo.environment["ZIMAGE_CAPTURES"] != nil)
    }
}

enum ZImageLab {
    static func path(_ key: String) throws -> URL {
        guard let value = ProcessInfo.processInfo.environment[key] else { throw ZImageError("\(key) is not set") }
        return URL(fileURLWithPath: value)
    }
    static func capture(_ name: String) throws -> [String: MLXArray] { try loadArrays(url: try path("ZIMAGE_CAPTURES").appendingPathComponent(name)) }

    /// Relative L2 and cosine in float32; shapes must match first.
    static func compare(_ label: String, _ got: MLXArray, _ want: MLXArray) -> (relL2: Float, cosine: Float) {
        #expect(got.shape == want.shape, "\(label): \(got.shape) vs \(want.shape)")
        let x = got.asType(.float32).flattened(), y = want.asType(.float32).flattened()
        #expect(all(isFinite(x)).item(Bool.self), "\(label) is not finite")
        let rel = (norm(x - y) / norm(y)).item(Float.self), cos = (sum(x * y) / (norm(x) * norm(y))).item(Float.self)
        print("ZIMAGE PARITY \(label): rel L2 \(rel), cosine \(cos)")
        if let out = ProcessInfo.processInfo.environment["ZIMAGE_PARITY_OUT"],
            let line = try? JSONSerialization.data(withJSONObject: ["component": label, "rel_l2": rel, "cosine": cos], options: [.sortedKeys])
        {
            if !FileManager.default.fileExists(atPath: out) { FileManager.default.createFile(atPath: out, contents: nil) }
            if let handle = FileHandle(forWritingAtPath: out) { handle.seekToEndOfFile(); handle.write(line + Data("\n".utf8)); try? handle.close() }
        }
        return (rel, cos)
    }

    static func step(_ model: ZImageTransformer, capture: [String: MLXArray], time: Float, key: String) -> MLXArray {
        let latents = capture["latents"]!, caption = capture["caption"]!
        let rope = ZImageRopeTables(gridH: latents.dim(1) / 2, gridW: latents.dim(2) / 2, captionLength: caption.dim(0), config: model.config)
        let v = model(latents, t: time, caption: caption, rope: rope)
        eval(v)
        return v
    }
}

/// DiT references are mflux in BF16 run in diffusers' timestep order (the sinusoid cast to BF16 before the MLP, as the
/// maker's pipeline and this port do): `capture_ref.py dit … diffusers`. Bounds are the reference's measured BF16 floors
/// (lab/scripts/dit_probe.py: mflux against itself with only that rounding order changed), not tuned to pass. Primary
/// checks: t = 0 on the seeded noise (the real first step) and the in-distribution second step (secondStepMatchesMflux,
/// floor 0.028). At t = 0.3 on pure noise, an off-distribution input, mflux moves by 0.060 (Turbo) and 0.183
/// (NitroFusion 2) under that one change, so that point is a recorded stress check only: finite, cosine above 0.99.
enum ZImageFloor {
    static func bound(_ key: String, nitro: Bool) -> (relL2: Float, cosine: Float) {
        key == "out_t0" ? (0.035, 0.999) : (.infinity, 0.99)
    }
}

@Suite(.serialized) struct ZImageParity {
    init() {
        useZImageMetallib()
        Memory.cacheLimit = 256 << 20
    }

    @Test(.zImageHeavy) func textEncoderMatchesTransformers() throws {
        let capture = try ZImageLab.capture("te.safetensors")
        let te = try ZImageLab.path("ZIMAGE_TE")
        let tokenizer = try KleinTextEncoder.tokenizer(directory: te.appendingPathComponent("tokenizer"))
        let model = try ZImageWeights.textEncoder(directory: te.appendingPathComponent("text_encoder"))
        #expect(model.layers.count == 35)
        let prompt = "A red fox sitting in fresh snow at dawn beside a wooden sign that reads \"OPEN\", soft golden light, 35mm photo."
        let ids = ZImagePrompt.tokenize(prompt, tokenizer: tokenizer)
        #expect(ids == capture["ids"]!.asArray(Int32.self).map(Int.init), "token ids differ from the maker's tokenizer and template")
        var first: MLXArray?
        let features = model(MLXArray(ids.map(Int32.init), [1, ids.count])) { name, h in if name == "layer-0" { first = h[0] } }
        eval(features)
        let l0 = ZImageLab.compare("text encoder layer 0", first!, capture["layer0"]!)
        let s = ZImageLab.compare("text encoder hidden_states[-2]", features, capture["features"]!)
        #expect(l0.relL2 < 0.02 && s.relL2 < 0.05 && s.cosine > 0.998)
        Memory.clearCache()
    }

    @Test(.zImageHeavy) func turboStepMatchesMflux() throws {
        let capture = try ZImageLab.capture("dit-turbo-dorder.safetensors")
        let model = try ZImageWeights.transformer(directory: try ZImageLab.path("ZIMAGE_TURBO").appendingPathComponent("transformer"))
        for (key, time) in [("out_t0", Float(0)), ("out_t1", Float(0.3))] {
            let s = ZImageLab.compare("Z-Image Turbo DiT step \(key)", ZImageLab.step(model, capture: capture, time: time, key: key), capture[key]!)
            let b = ZImageFloor.bound(key, nitro: false)
            #expect(s.relL2 < b.relL2 && s.cosine > b.cosine)
        }
        Memory.clearCache()
    }

    @Test(.zImageHeavy) func nitroFusion2StepMatchesMfluxWithAndWithoutLoRA() throws {
        let snapshot = try ZImageLab.path("ZIMAGE_NF2")
        let model = try ZImageWeights.transformer(directory: snapshot.appendingPathComponent("transformer"))
        let plain = try ZImageLab.capture("dit-nf2-dorder.safetensors")
        for (key, time) in [("out_t0", Float(0)), ("out_t1", Float(0.3))] {
            let s = ZImageLab.compare("NitroFusion 2 DiT step \(key)", ZImageLab.step(model, capture: plain, time: time, key: key), plain[key]!)
            let b = ZImageFloor.bound(key, nitro: true)
            #expect(s.relL2 < b.relL2 && s.cosine > b.cosine)
        }
        let adapters = try ZImageWeights.attachLoRA(file: snapshot.appendingPathComponent(ZImageWeights.loraFile), to: model)
        #expect(adapters.count == 270)
        let merged = try ZImageLab.capture("dit-nf2-lora-dorder.safetensors")
        for a in adapters { a.scale = 0.5 }
        defer { for a in adapters { a.scale = 0 } }
        for (key, time) in [("out_t0", Float(0)), ("out_t1", Float(0.3))] {
            let s = ZImageLab.compare("NitroFusion 2 DiT step \(key) + LoRA 0.5", ZImageLab.step(model, capture: merged, time: time, key: key), merged[key]!)
            let b = ZImageFloor.bound(key, nitro: true)
            #expect(s.relL2 < b.relL2 && s.cosine > b.cosine)
        }
        Memory.clearCache()
    }

    /// The recipe's own second step (x₁ = noise + Δσ·v₀ from the reference's first step), an in-distribution input:
    /// Turbo at σ₁ = 0.954545438 (8 steps), NitroFusion 2 at σ₁ = 0.857142866 after its LoRA first step (2 steps).
    @Test(.zImageHeavy, arguments: [("ZIMAGE_TURBO", "dit-turbo-step2.safetensors", Float(0.954545438)), ("ZIMAGE_NF2", "dit-nf2-step2.safetensors", Float(0.857142866))])
    func secondStepMatchesMflux(_ snapshot: String, _ file: String, _ sigma: Float) throws {
        let capture = try ZImageLab.capture(file)
        let model = try ZImageWeights.transformer(directory: try ZImageLab.path(snapshot).appendingPathComponent("transformer"))
        let v = ZImageLab.step(model, capture: capture, time: ZImageSchedule.time(sigma), key: "out_t0")
        let s = ZImageLab.compare("\(snapshot == "ZIMAGE_TURBO" ? "Z-Image Turbo" : "NitroFusion 2") DiT second step", v, capture["out_t0"]!)
        #expect(s.relL2 < 0.04 && s.cosine > 0.999) // floor 0.028 for both models
        Memory.clearCache()
    }

    @Test(.zImageHeavy) func vaeDecodeMatchesMflux() throws {
        let capture = try ZImageLab.capture("vae.safetensors")
        let vae = try ZImageWeights.vae(directory: try ZImageLab.path("ZIMAGE_VAE").appendingPathComponent("vae"))
        let image = vae.decode(capture["latents"]!, dtype: .bfloat16)
        eval(image)
        let s = ZImageLab.compare("VAE decode", image[0].transposed(2, 0, 1), capture["image"]!)
        // The BF16 floor, measured: mflux's own two decoders (BF16 GroupNorm whole image, float32 GroupNorm strips)
        // differ by rel L2 0.0245 on these latents (lab/scripts/vae_floor.py); the port differs by 0.0247.
        #expect(s.relL2 < 0.035 && s.cosine > 0.999)
        Memory.clearCache()
    }
}
