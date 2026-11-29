// SPDX-License-Identifier: MIT
// Strict loading from diffusers-layout directories: every module parameter is filled and every checkpoint tensor that
// belongs to the served path is consumed, so a partial load fails here instead of drawing a broken image. The
// transformer comes from the model's own snapshot (Z-Image Turbo's BF16 DiT, or NitroFusion 2's); the Qwen3-4B text
// encoder, its tokenizer and the VAE are shared assets (one copy on disk for both models).
import Flux3Klein
import Foundation
import MLX
import MLXNN
import ModelPrecision

public enum ZImageWeights {
    /// Files the runner reads, relative to the model snapshot, the text-encoder asset and the VAE asset.
    public static let transformerFiles = [
        "transformer/diffusion_pytorch_model-00001-of-00003.safetensors", "transformer/diffusion_pytorch_model-00002-of-00003.safetensors",
        "transformer/diffusion_pytorch_model-00003-of-00003.safetensors"
    ]
    public static let loraFile = "nf2-dedistill-lora.safetensors"
    public static let textEncoderFiles = [
        "text_encoder/config.json", "text_encoder/model-00001-of-00002.safetensors", "text_encoder/model-00002-of-00002.safetensors",
        "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"
    ]
    public static let vaeFiles = ["vae/config.json", "vae/diffusion_pytorch_model.safetensors"]

    static func archives(_ directory: URL) throws -> [URL] {
        let files = try FileManager.default.contentsOfDirectory(at: directory.resolvingSymlinksInPath(), includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !files.isEmpty else { throw ZImageError("No safetensors in \(directory.lastPathComponent)/.") }
        return files
    }

    /// Tensors of `files`, renamed by `name` (nil skips a tensor without reading it), reshaped by `layout`, cast to `dtype`.
    static func tensors(_ files: [URL], dtype: DType, name: (String) -> String?, layout: (MLXArray) -> MLXArray = { $0 }) throws -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for file in files {
            let archive = try TensorArchive(file)
            for key in archive.entries.keys.sorted() {
                guard let target = name(key) else { continue }
                guard out[target] == nil else { throw ZImageError("\(target) appears twice in \(file.deletingLastPathComponent().lastPathComponent)/.") }
                // One tensor's file bytes live at a time, so loading never holds a component twice.
                out[target] = try autoreleasepool {
                    let value = layout(try archive.array(key))
                    let cast = value.dtype == dtype || ![.float16, .bfloat16, .float32].contains(value.dtype) ? value : value.asType(dtype)
                    eval(cast)
                    return cast
                }
            }
        }
        return out
    }

    static func apply(_ weights: [String: MLXArray], to model: Module, label: String) throws {
        let expected = Set(model.parameters().flattened().map(\.0)), given = Set(weights.keys)
        let missing = expected.subtracting(given).sorted(), unused = given.subtracting(expected).sorted()
        guard missing.isEmpty, unused.isEmpty else {
            throw ZImageError(
                "\(label) weights do not match: \(missing.count) missing (\(missing.prefix(3).joined(separator: ", "))), \(unused.count) unused (\(unused.prefix(3).joined(separator: ", ")))."
            )
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)
    }

    // MARK: Transformer

    /// diffusers names → this module tree (Transformer.swift).
    public static func transformerName(_ key: String) -> String {
        var k = key
        for (from, to) in [
            ("all_x_embedder.2-1.", "x_embedder."), ("all_final_layer.2-1.adaLN_modulation.1.", "final_layer.adaLN_modulation."),
            ("all_final_layer.2-1.", "final_layer."), ("t_embedder.mlp.0.", "t_embedder.linear1."), ("t_embedder.mlp.2.", "t_embedder.linear2."),
            ("cap_embedder.0.", "cap_norm."), ("cap_embedder.1.", "cap_linear.")
        ] where k.hasPrefix(from) {
            k = to + k.dropFirst(from.count)
            break
        }
        return k.replacingOccurrences(of: ".adaLN_modulation.0.", with: ".adaLN_modulation.").replacingOccurrences(of: ".to_out.0.", with: ".to_out.")
    }

    public static func transformer(directory: URL, dtype: DType = .bfloat16) throws -> ZImageTransformer {
        let raw = try tensors(try archives(directory), dtype: dtype, name: { $0 })
        let model = ZImageTransformer(try ZImageTransformerConfig.inferred(from: raw.mapValues(\.shape)))
        try apply(try renamed(raw, transformerName), to: model, label: "Transformer")
        return model
    }

    /// `values` under the names `name` gives; two keys that map to one name are refused (a checkpoint carrying both
    /// spellings of a tensor), where `Dictionary(uniqueKeysWithValues:)` would crash the worker.
    static func renamed<Value>(_ values: [String: Value], _ name: (String) -> String) throws -> [String: Value] {
        var out: [String: Value] = [:]
        for key in values.keys.sorted() {
            let mapped = name(key)
            guard out[mapped] == nil else { throw ZImageError("\(mapped) appears twice in the checkpoint.") }
            out[mapped] = values[key]
        }
        return out
    }

    /// PEFT LoRA keys `transformer.<diffusers path>.lora_A.weight` / `lora_B.weight` → (module path, A, B).
    public static func loraName(_ key: String) -> (path: String, isA: Bool)? {
        guard key.hasPrefix("transformer.") else { return nil }
        let isA = key.hasSuffix(".lora_A.weight"), isB = key.hasSuffix(".lora_B.weight")
        guard isA || isB else { return nil }
        let module = String(key.dropFirst("transformer.".count).dropLast(".lora_A.weight".count))
        let mapped = transformerName(module + ".weight")
        return (String(mapped.dropLast(".weight".count)), isA)
    }

    /// Attaches every adapter in `file` to the transformer (scale 0 until a step sets it). Every adapter must find its
    /// Linear and match its shape; returns the attached adapters.
    @discardableResult
    public static func attachLoRA(file: URL, to model: ZImageTransformer, dtype: DType = .bfloat16) throws -> [ZImageLoRA] {
        var a: [String: MLXArray] = [:], b: [String: MLXArray] = [:]
        let archive = try TensorArchive(file)
        for key in archive.entries.keys.sorted() {
            guard let (path, isA) = loraName(key) else { throw ZImageError("Unexpected tensor \(key) in the LoRA file.") }
            let value = try archive.array(key).asType(dtype)
            eval(value)
            if isA { a[path] = value } else { b[path] = value }
        }
        guard Set(a.keys) == Set(b.keys), !a.isEmpty else { throw ZImageError("The LoRA file's A and B matrices do not pair up.") }
        let targets = model.adaptable()
        var attached: [ZImageLoRA] = []
        for path in a.keys.sorted() {
            guard let linear = targets[path] else { throw ZImageError("The LoRA adapts \(path), which the transformer does not have.") }
            let (wa, wb) = (a[path]!, b[path]!)
            guard wa.dim(1) == linear.weight.dim(1), wb.dim(0) == linear.weight.dim(0), wa.dim(0) == wb.dim(1) else {
                throw ZImageError("The LoRA for \(path) does not match its Linear's shape.")
            }
            let lora = ZImageLoRA(a: wa, b: wb)
            linear.lora = lora
            attached.append(lora)
        }
        return attached
    }

    // MARK: Text encoder

    /// `model.X` → `X` for the embedding and the layers below `depth`; nil for deeper layers, the final norm and any head.
    public static func textEncoderName(_ key: String, depth: Int) -> String? {
        guard key.hasPrefix("model.") else { return nil }
        let name = String(key.dropFirst(6))
        if name.hasPrefix("embed_tokens.") { return name }
        guard name.hasPrefix("layers."), let index = Int(name.dropFirst(7).prefix { $0 != "." }) else { return nil }
        return index < depth ? name : nil
    }

    public static func textEncoder(directory: URL, dtype: DType = .bfloat16) throws -> ZImageTextEncoder {
        let config = try Flux3TextConfig(json: Data(contentsOf: directory.appendingPathComponent("config.json")))
        let depth = ZImagePrompt.depth(layers: config.layers)
        let weights = try tensors(try archives(directory), dtype: dtype, name: { textEncoderName($0, depth: depth) })
        let model = ZImageTextEncoder(config)
        try apply(weights, to: model, label: "Text encoder")
        return model
    }

    // MARK: VAE

    /// The decoder half (`decoder.*`); encoder tensors are skipped.
    public static func vaeName(_ key: String) -> String? {
        guard key.hasPrefix("decoder.") else { return nil }
        return key.replacingOccurrences(of: ".to_out.0.", with: ".to_out.")
    }

    public static func vae(directory: URL, dtype: DType = .bfloat16) throws -> ZImageVAE {
        let weights = try tensors(
            try archives(directory), dtype: dtype, name: vaeName, layout: { $0.ndim == 4 ? $0.transposed(0, 2, 3, 1) : $0 }) // OIHW → OHWI
        let model = ZImageVAE()
        try apply(weights, to: model, label: "VAE")
        return model
    }
}
