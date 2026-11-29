// SPDX-License-Identifier: Apache-2.0
// From xocialize/ltx-2-mlx-swift (Apache-2.0, ../../LICENSE-ltx-2-mlx-swift) at 8b9395080d1cd1e70bae89c2fa4ff98f718db3e1, Sources/LTX2/Gemma4Encoder.swift.
// Modified for Arsenal (PORTED-FROM.md lists the changes).
// Gemma4Encoder.swift — loading the LTX-2.5 in-dir text encoder.
//
// Sibling of `GemmaEncoder` for the Lightricks-tuned `gemma4_unified` checkpoint that
// LTX-2.5 conversions ship inside the model directory (`gemma4-12b-ltx-v1/`).
//
// ⚠️ The checkpoint resolves through mlx-swift-lm's factory to `Gemma4Model` (the wrapper),
// NOT to `Gemma4TextModel`. The 49-state tap extends the latter, so the wrapper's
// `languageModel` must be reachable — it is, at `@_spi(GemmaEncoder)` scope
// (ml-explore/mlx-swift-lm#530).
//
// ⚠️ TOKENIZATION DIFFERS FROM 2.3 AND THE DIFFERENCE IS SILENT. The 2.5 tokenizer's
// post_processor is `single: [Sequence A]` with no special tokens, so it emits NO `<bos>`,
// where Gemma-3's `single: [SpecialToken <bos>, Sequence A]` does. `GemmaEncoder.tokenize`
// relies on the post_processor, so it is correct on 2.3 only by accident of that config.
// BOS is prepended explicitly here, matching the oracle.

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN
import Tokenizers

// Arsenal: loads the vendored Gemma4TextModel (VendoredGemma4Text.swift) straight from the checkpoint's shards and the
// tokenizer through swift-transformers, instead of upstream's `#huggingFaceLoadModel` + `@_spi(GemmaEncoder)` route
// (mlx-swift-lm 3.33). Weights, quantization (affine, from config.json) and the hidden-state tap are the same.
public struct Gemma4Encoder {
    public let model: Gemma4TextModel
    public let tokenizer: any Tokenizers.Tokenizer

    public init(model: Gemma4TextModel, tokenizer: any Tokenizers.Tokenizer) {
        self.model = model
        self.tokenizer = tokenizer
    }

    struct Configuration: Decodable {
        struct Quantization: Decodable { let group_size: Int; let bits: Int }
        let text_config: Gemma4TextConfiguration
        let quantization: Quantization?
    }

    /// Load the tuned Gemma-4 encoder from a local directory (`gemma4-12b-ltx-v1/`).
    public static func load(directory: URL) async throws -> Gemma4Encoder {
        let config = try JSONDecoder().decode(Configuration.self, from: Data(contentsOf: directory.appending(path: "config.json")))
        let model = Gemma4TextModel(config.text_config)
        var weights: [String: MLXArray] = [:]
        let shards = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        for shard in shards {
            for (key, value) in try MLX.loadArrays(url: shard) {
                // gemma4_unified keeps the text tower under language_model.model.*; the other towers are unused here.
                guard key.hasPrefix("language_model.") else { continue }
                weights[String(key.dropFirst("language_model.".count))] = value
            }
        }
        weights = model.sanitize(weights: weights)
        if let q = config.quantization {
            quantize(model: model) { path, _ in weights["\(path).scales"] != nil ? (q.group_size, q.bits, .affine) : nil }
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        return Gemma4Encoder(model: model, tokenizer: tokenizer)
    }

    /// Additive (B,1,T,T) mask: causal plus left padding, applied uniformly to every layer (the upstream port's
    /// `GemmaEncoder.combinedMask`, kept here now that the Gemma-3 encoder is not ported).
    public static func combinedMask(attentionMask: MLXArray) -> MLXArray {
        let B = attentionMask.dim(0), T = attentionMask.dim(1)
        let causal = MLX.triu(MLXArray.ones([T, T]) * Float(-1e9), k: 1).asType(.bfloat16)
        let pad = (1.0 - attentionMask.asType(.bfloat16).reshaped(B, 1, 1, T)) * Float(-1e9)
        return causal.reshaped(1, 1, T, T) + pad
    }

    /// `bos_token_id` / `pad_token_id` read from the checkpoint's config.json.
    ///
    /// Read rather than hardcoded: the oracle pads with `pad_token_id` (0 = `<pad>`), and the
    /// 2.3 Swift path's use of `unknownTokenId` (3 = `<unk>`) was only ever benign by accident
    /// of the connector discarding padded positions.
    public static func specialTokenIds(directory: URL) throws -> (bos: Int, pad: Int) {
        let data = try Data(contentsOf: directory.appending(path: "config.json"))
        let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] ?? [:]
        let text = (root["text_config"] as? [String: Any]) ?? root
        let bos = (text["bos_token_id"] as? Int) ?? (root["bos_token_id"] as? Int) ?? 2
        let pad = (text["pad_token_id"] as? Int) ?? (root["pad_token_id"] as? Int) ?? 0
        return (bos, pad)
    }

    /// Tokenize + left-pad, with the manual BOS the 2.5 tokenizer does not supply.
    ///
    /// ⟲ **CORRECTED 2026-08-16 (AB-T-0059): over-length input now keeps the FIRST `maxLength`
    /// tokens, not the last.** The previous implementation kept the LAST — inherited from the
    /// oracle, and WRONG against the vendor. Verified against `Lightricks/LTX-2` v1.2.0
    /// `ltx_core/text_encoders/gemma/tokenizer.py:31-63`, which does
    /// `tokenizer(text, truncation=True, max_length=…)` and then `[bos, *ids][: max_length]` —
    /// both of which keep the FRONT, because the vendor sets `padding_side` explicitly but never
    /// `truncation_side`, and the Gemma-4 `tokenizer_config.json` does not set it either, so HF's
    /// default applies. **Measured, not assumed:** `tk.truncation_side == "right"` on the real
    /// checkpoint, and a >1024-token probe with distinct head/tail markers kept the head and
    /// dropped the tail.
    ///
    /// The old behaviour was doubly wrong on a long prompt: it conditioned on the prompt's TAIL
    /// where the vendor uses its HEAD, and it discarded the BOS it had just prepended.
    ///
    /// Order matters and mirrors the vendor exactly: encode → truncate to `maxLength` (front) →
    /// prepend `<bos>` if absent → re-clip to `maxLength` (front, so an exactly-full prompt loses
    /// its LAST token rather than the BOS) → left-pad with `pad_token_id`.
    public static func tokenize(
        _ text: String,
        tokenizer tk: any Tokenizers.Tokenizer,
        bosId: Int,
        padId: Int,
        maxLength: Int = 1024
    ) -> (tokenIds: MLXArray, mask: MLXArray) {
        var tokens = tk.encode(text: text.trimmingCharacters(in: .whitespacesAndNewlines))
        if tokens.count > maxLength { tokens = Array(tokens.prefix(maxLength)) }   // HF truncation_side=right
        if tokens.first != bosId { tokens = Array(([bosId] + tokens).prefix(maxLength)) }
        let pad = maxLength - tokens.count
        let ids = Array(repeating: padId, count: pad) + tokens
        let m = Array(repeating: 0, count: pad) + Array(repeating: 1, count: tokens.count)
        return (MLXArray(ids.map { Int32($0) }).reshaped(1, maxLength),
                MLXArray(m.map { Int32($0) }).reshaped(1, maxLength))
    }

    /// The 49 hidden states, with the caller-supplied uniform mask on every layer.
    public func allHiddenStates(tokenIds: MLXArray, attentionMask: MLXArray) throws -> [MLXArray] {
        let mask = Gemma4Encoder.combinedMask(attentionMask: attentionMask)
        return try model.allHiddenStates(tokenIds, mask: .array(mask))
    }
}
