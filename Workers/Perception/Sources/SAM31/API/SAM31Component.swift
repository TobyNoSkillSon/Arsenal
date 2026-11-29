// SPDX-License-Identifier: MIT
// SAM 3.1 as a component of another model's runner (HairDeck's text-prompted hair and face masks): the same converted
// snapshot layout and conversion as the sam3.1 model folder, loaded from a directory of that model's base snapshot.
import Foundation
import IntegrationKit
import MLX
import MLXNN

extension SAM31Model {
    /// A converted SAM 3.1 snapshot (`config.json` and `model.safetensors` in the port's layout, as Get stores them) with
    /// the CLIP tokenizer directory (`merges.txt`, `vocab.json`) that text prompts need. FP16.
    public static func component(weights: URL, tokenizer: URL) throws -> SAM31Model {
        let config = try ModelConfig.load(from: weights)
        let root = SAM31Root(config)
        _ = try NativePrecisionTier("fp16").load(
            root, archives: [weights.appendingPathComponent("model.safetensors")], map: NativeSAM31.map, eligible: { _, _ in false })
        root.train(false)
        try NativeParameters.requireHalf(Dictionary(uniqueKeysWithValues: root.parameters().flattened()))
        let model = SAM31Model(nativeConfig: config, root: root)
        model.textTokenizer = try CLIPTokenizer.load(directory: tokenizer)
        return model
    }
}

extension NativeSAM31 {
    /// Converts Meta's facebook/sam3.1 files in `source` into `destination` exactly as the sam3.1 folder's Get does
    /// (`cast:sam31-fp16-v3`), for a model that declares SAM 3.1 as an `[[asset]] into` component.
    public static func convertComponent(source: URL, destination: URL, half: DType, cancellation: NativeCancellation) throws {
        try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
        let context = NativeConversionContext(source: source, assets: [:], destination: destination, precision: "fp16", half: half)
        _ = try OfficialCheckpoint.convert(context, cancellation: cancellation, dropping: unusedTensors, receipt: false)
    }
}
