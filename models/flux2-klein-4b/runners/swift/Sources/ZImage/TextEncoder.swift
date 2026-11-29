// SPDX-License-Identifier: MIT
// Z-Image's conditioner: Qwen3-4B over the thinking chat template (diffusers `apply_chat_template(...,
// add_generation_prompt=True, enable_thinking=True)`), truncated at 512 tokens; the features are hidden_states[-2], the
// stream after 35 of the 36 layers, for the real tokens only. The last layer, the final norm and the head never load.
// The layers are FLUX 3's Qwen language-tower layers (Flux3Klein `Flux3QwenLayer`: the same Qwen3 block, fused RMSNorm,
// rotate-half RoPE). Padding is never fed: diffusers right-pads to 512 and masks it, and with causal attention the real
// tokens' states do not depend on the pads, so encoding only the real tokens gives the same features.
import Flux3Klein
import Foundation
import MLX
import MLXFast
import MLXNN
import Tokenizers

public enum ZImagePrompt {
    public static let maxLength = 512
    /// hidden_states[-2] of a 36-layer tower: the stream after 35 layers.
    public static func depth(layers: Int) -> Int { layers - 1 }

    /// Qwen3's chat template for one user message with a generation prompt and thinking enabled (no empty think block).
    public static func chatPrompt(_ prompt: String) -> String {
        "<|im_start|>user\n\(prompt)<|im_end|>\n<|im_start|>assistant\n"
    }

    public static func tokenize(_ prompt: String, tokenizer: any Tokenizer) -> [Int] {
        Array(tokenizer.encode(text: chatPrompt(prompt), addSpecialTokens: false).prefix(maxLength))
    }
}

public final class ZImageTextEncoder: Module {
    public let config: Flux3TextConfig
    @ModuleInfo(key: "embed_tokens") var embed: Embedding
    @ModuleInfo public var layers: [Flux3QwenLayer]

    public init(_ c: Flux3TextConfig) {
        config = c
        _embed.wrappedValue = Embedding(embeddingCount: c.vocabulary, dimensions: c.hidden)
        _layers.wrappedValue = (0..<ZImagePrompt.depth(layers: c.layers)).map { _ in Flux3QwenLayer(c) }
    }

    /// cos/sin [1, 1, L, headDim]: float32 angles (transformers' Qwen3RotaryEmbedding), cast to `dtype`.
    public func rope(length: Int, dtype: DType) -> (MLXArray, MLXArray) {
        let d = config.headDim
        let exponent = MLXArray(stride(from: 0, to: d, by: 2).map { Float($0) }) / Float(d)
        let inv = 1 / MLX.pow(MLXArray(Float(config.ropeTheta)), exponent)
        let freqs = MLXArray(0..<length).asType(.float32).reshaped(-1, 1) * inv.reshaped(1, -1)
        let emb = concatenated([freqs, freqs], axis: -1)
        return (MLX.cos(emb).asType(dtype).reshaped(1, 1, length, d), MLX.sin(emb).asType(dtype).reshaped(1, 1, length, d))
    }

    /// ids [1, L] (real tokens only) → features [L, hidden] in the weights' dtype.
    public func callAsFunction(_ ids: MLXArray, trace: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        let length = ids.dim(1)
        var h = embed(ids)
        let mask = Flux3TextEncoder.mask(length: length, valid: length, dtype: h.dtype)
        let (cos, sin) = rope(length: length, dtype: h.dtype)
        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: mask, cos: cos, sin: sin)
            trace?("layer-\(i)", h)
        }
        return h[0]
    }
}
