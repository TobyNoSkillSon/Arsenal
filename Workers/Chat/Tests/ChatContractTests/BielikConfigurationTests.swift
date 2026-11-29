// SPDX-License-Identifier: MIT
import Testing
import ChatContract

struct BielikConfigurationTests {
    /// The pinned speakleash/Bielik-11B-v3.0-Instruct-MLX-8bit config.json fields the gate reads.
    func vendor8bit() -> [String: Any] {
        [
            "model_type": "llama", "num_hidden_layers": 50, "hidden_size": 4096, "intermediate_size": 14336,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 32128,
            "max_position_embeddings": 32768, "tie_word_embeddings": false, "torch_dtype": "bfloat16",
            "quantization": ["group_size": 64, "bits": 8, "mode": "affine"]
        ]
    }
    @Test func vendorInt8IsApprovedButNotSource() throws {
        let config = try ChatConfiguration(vendor8bit())
        #expect(config.architecture == .bielik11b); #expect(config.maximumContext == 32768); #expect(!config.bf16Source)
    }
    @Test func bf16ReleaseIsSource() throws {
        var config = vendor8bit(); config["quantization"] = nil
        #expect(try ChatConfiguration(config).bf16Source)
    }
    @Test func otherLlamaIsRejected() throws {
        var config = vendor8bit(); config["num_hidden_layers"] = 32
        #expect(throws: (any Error).self) { try ChatConfiguration(config) }
        config = vendor8bit(); config["vocab_size"] = 32000
        #expect(throws: (any Error).self) { try BielikConfiguration(config) }
    }
}
