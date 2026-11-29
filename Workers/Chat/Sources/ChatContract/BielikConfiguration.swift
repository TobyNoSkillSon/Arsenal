// SPDX-License-Identifier: MIT
import Foundation

/// SpeakLeash Bielik 11B v3.0 Instruct: a Llama-layout decoder (Mistral 7B v0.2 depth-upscaled to 50 layers).
/// The approved identity is checked field by field; a different Llama checkpoint is not admitted by this gate.
public struct BielikConfiguration {
    public let maximumContext: Int
    public let bf16Source: Bool
    public init(_ config: [String: Any]) throws {
        guard config["model_type"] as? String == "llama",
            config["num_hidden_layers"] as? Int == 50,
            config["hidden_size"] as? Int == 4096,
            config["intermediate_size"] as? Int == 14336,
            config["num_attention_heads"] as? Int == 32,
            config["num_key_value_heads"] as? Int == 8,
            config["head_dim"] as? Int ?? 128 == 128,
            config["vocab_size"] as? Int == 32128,
            config["tie_word_embeddings"] as? Bool ?? false == false
        else {
            throw ChatFailure("unsupported", "This native chat runner supports only Bielik 11B v3.0's approved Llama text architecture.")
        }
        maximumContext = config["max_position_embeddings"] as? Int ?? 32768
        let dtype = config["torch_dtype"] as? String ?? config["dtype"] as? String
        bf16Source = config["quantization"] == nil && dtype == "bfloat16"
    }
}

/// The chat runner's approved model identities. Dependency registries are not a catalog of allowed models.
public enum ChatArchitecture: String, Sendable {
    case qwen38 = "qwen3.8"
    case bielik11b = "bielik-11b-v3"
}

public struct ChatConfiguration {
    public let architecture: ChatArchitecture
    public let maximumContext: Int
    public let bf16Source: Bool
    public init(_ config: [String: Any]) throws {
        if let qwen = try? QwenConfiguration(config) {
            architecture = .qwen38; maximumContext = qwen.maximumContext; bf16Source = qwen.bf16Source
        } else if let bielik = try? BielikConfiguration(config) {
            architecture = .bielik11b; maximumContext = bielik.maximumContext; bf16Source = bielik.bf16Source
        } else {
            throw ChatFailure("unsupported", "This native chat runner supports only Qwen3.8-27B and Bielik 11B v3.0 text architectures.")
        }
    }
}
