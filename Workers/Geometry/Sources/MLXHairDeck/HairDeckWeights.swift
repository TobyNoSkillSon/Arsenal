// SPDX-License-Identifier: Apache-2.0
// Released checkpoint names (hyz317/HairDeck @ 7d2e07c, ckpt/<model>/model.safetensors) -> this MLX graph.
import Foundation
import MLX

public enum HairDeckWeights {
    /// The released files the runner reads, relative to the snapshot.
    public static let imageModel = "ckpt/image_model/model.safetensors"
    public static let colorModel = "ckpt/color_model/model.safetensors"
    public static let chainModel = "ckpt/chain_model/model.safetensors"
    public static let cardVAE = "ckpt/card_vae/model.safetensors"
    public static let vaeStats = "ckpt/card_vae/stats.json"
    public static let latentStats = "ckpt/card_vae/latent_stats_head.json"
    public static let tokenStats = "data/token_stats_head.json"
    public static let chainStats = "data/spring/chain_stats_head.json"
    /// Converted components of the base snapshot (`[[asset]] into`).
    public static let dinoComponent = "components/hairdeck-dinov3"
    public static let samComponent = "components/hairdeck-sam31"

    /// Tensor counts of the released files (from their headers).
    public static let tensorCounts = [imageModel: 236, colorModel: 244, chainModel: 172, cardVAE: 108]

    /// `nn.Sequential` indices of the two-layer MLPs -> `fc1` / `fc2`.
    static func sequential(_ key: String) -> String {
        var parts = key.split(separator: ".").map(String.init)
        for i in 1..<parts.count where ["t_mlp", "pool_mlp", "mlp", "from_z", "n_head"].contains(parts[i - 1]) {
            if parts[i] == "0" { parts[i] = "fc1" } else if parts[i] == "2" { parts[i] = "fc2" }
        }
        return parts.joined(separator: ".")
    }

    /// Image DiT (`ImgSetDiT`): `ctx_pos` is the condition position table.
    public static func image(_ key: String) -> String? {
        key == "ctx_pos" ? "cond_pos" : sequential(key)
    }

    /// Colour model: the image network under `dit.` plus its colour head.
    public static func color(_ key: String) -> String? {
        key.hasPrefix("dit.") ? image(String(key.dropFirst(4))).map { "dit." + $0 } : sequential(key)
    }

    /// Chain DiT: its condition is `card_norm` / `card_proj` / `card_pos`; the base class's unused `cond_*` and `head_*`
    /// are dropped.
    public static func chain(_ key: String) -> String? {
        if key.hasPrefix("cond_") || key.hasPrefix("head_") { return nil }
        if key.hasPrefix("card_") { return "cond_" + key.dropFirst(5) }
        return sequential(key)
    }

    /// Card VAE: the decoder only (`dec.blocks` -> `blocks`); the encoder (`enc`, `inp`, `pe_enc`, `cls`, `to_z`) is dropped.
    public static func vae(_ key: String) -> String? {
        if key.hasPrefix("enc.") || key.hasPrefix("inp.") || key.hasPrefix("to_z.") || key == "pe_enc" || key == "cls" { return nil }
        return sequential(key.hasPrefix("dec.") ? String(key.dropFirst(4)) : key)
    }

    public static func loader(_ name: @escaping (String) -> String?) -> (String, MLXArray) -> (String, MLXArray)? {
        { key, value in name(key).map { ($0, value) } }
    }

    /// Get stores FP16 only: the 16-bit HairDeck networks are 0.8 GB, so no 8- or 4-bit tier is offered.
    public static func eligible(_ name: String, _ shape: [Int]) -> Bool { false }
}
