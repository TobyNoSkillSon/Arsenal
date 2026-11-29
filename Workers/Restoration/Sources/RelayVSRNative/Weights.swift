// SPDX-License-Identifier: Apache-2.0. MLX-Swift port of kopperx/RelayVSR @ e8567733 (see PORTED-FROM.md).
// The release holds two files with the maker's PyTorch layouts: `wan.safetensors` (BF16, 834 tensors including the
// prompt embedding) and `flash.safetensors` (FP32, 200 tensors). Get casts both to FP16 in place, layouts unchanged;
// load maps them onto the MLX modules here and verifies that no key is missing or left over.
import Foundation
import MLX
import MLXNN

public enum RelayVSRWeights {
    public static let wanFile = "wan.safetensors", flashFile = "flash.safetensors"
    public static let wanTensorCount = 834, flashTensorCount = 200
    /// Training-only head in the Flash checkpoint; inference never reads it.
    public static let unusedFlashPrefixes = ["condition_rgb_projection."]

    /// PyTorch → MLX layout for one Wan tensor: Conv3d patch embedding → Linear over (c, ph, pw); Conv2d OIHW → OHWI;
    /// RMSNorm2d [C, 1, 1] → [C].
    public static func mapWan(_ key: String, _ value: MLXArray) -> MLXArray {
        if key == "patch_embedding.weight" { return value.reshaped([value.dim(0), -1]) }
        if key.hasPrefix("lq_proj.conv"), key.hasSuffix(".weight"), value.ndim == 4 { return value.transposed(0, 2, 3, 1) }
        if key.hasPrefix("lq_proj.norm") { return value.reshaped([-1]) }
        return value
    }

    /// PyTorch → MLX layout for one Flash tensor (convolutions OIHW → OHWI); nil for keys inference does not load.
    public static func mapFlash(_ key: String, _ value: MLXArray) -> MLXArray? {
        if unusedFlashPrefixes.contains(where: key.hasPrefix) { return nil }
        if value.ndim == 4 { return value.transposed(0, 2, 3, 1) }
        return value
    }

    static func load(_ url: URL) throws -> [String: MLXArray] {
        guard FileManager.default.fileExists(atPath: url.path) else { throw RelayVSRError("RelayVSR weights missing: \(url.lastPathComponent)") }
        return try loadArrays(url: url)
    }

    /// The Wan keyframe model from `wan.safetensors`, cast to `dtype`, with the one-step constants prepared.
    public static func loadWan(directory: URL, dtype: DType) throws -> WanDiT {
        var arrays = try load(directory.appendingPathComponent(wanFile))
        guard arrays.count == wanTensorCount else { throw RelayVSRError("wan.safetensors has \(arrays.count) tensors, expected \(wanTensorCount)") }
        guard let prompt = arrays.removeValue(forKey: "prompt_embeds") else { throw RelayVSRError("wan.safetensors lacks prompt_embeds") }
        let wan = WanDiT()
        let mapped = Dictionary(uniqueKeysWithValues: arrays.map { ($0.key, mapWan($0.key, $0.value).asType(dtype)) })
        arrays.removeAll()
        try wan.update(parameters: ModuleParameters.unflattened(mapped), verify: [.all])
        eval(wan)
        wan.prepare(prompt: prompt.asType(dtype))
        return wan
    }

    /// The Flash decoder from `flash.safetensors`, cast to `dtype`.
    public static func loadFlash(directory: URL, dtype: DType) throws -> FlashDecoder {
        let arrays = try load(directory.appendingPathComponent(flashFile))
        guard arrays.count == flashTensorCount else { throw RelayVSRError("flash.safetensors has \(arrays.count) tensors, expected \(flashTensorCount)") }
        let flash = FlashDecoder()
        let mapped = Dictionary(uniqueKeysWithValues: arrays.compactMap { k, v in mapFlash(k, v).map { (k, $0.asType(dtype)) } })
        try flash.update(parameters: ModuleParameters.unflattened(mapped), verify: [.all])
        eval(flash)
        return flash
    }

    /// Load both checkpoints from a snapshot directory, cast to `dtype`.
    public static func load(directory: URL, dtype: DType) throws -> RelayVSRPipeline {
        RelayVSRPipeline(wan: try loadWan(directory: directory, dtype: dtype), flash: try loadFlash(directory: directory, dtype: dtype))
    }
}

public struct RelayVSRError: Error, CustomStringConvertible {
    public let description: String
    public init(_ description: String) { self.description = description }
}
