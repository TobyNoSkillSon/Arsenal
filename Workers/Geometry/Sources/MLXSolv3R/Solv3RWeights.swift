// SPDX-License-Identifier: Apache-2.0
// Released checkpoint names (DVLT-style, solv3r/model.py `_CHECKPOINT_KEYS`) -> this MLX graph.
import Foundation
import MLX

public enum Solv3RWeights {
    /// Tensors in `solv3r.safetensors` (jgkwak/solv3r @ c95998a2): 363, of which `mask_token` is unused at inference.
    public static let checkpointTensorCount = 363

    /// Maps one checkpoint name to its graph path; nil drops it (DINOv2's masked-training token).
    public static func mappedName(_ key: String) -> String? {
        var k = key
        if k == "base.patch_embed_encoder.mask_token" { return nil }
        let prefixes: [(String, String)] = [
            ("base.patch_embed_encoder.", "encoder."), ("base.camera_token", "camera_token"), ("base.register_token", "register_token"),
            ("base.ray_decoder.", "ray_head."), ("base.depth_decoder.", "depth_head."), ("base.camera_head.", "camera_head."), ("block.", "block.")
        ]
        if let (from, to) = prefixes.first(where: { k.hasPrefix($0.0) }) {
            k = to + k.dropFirst(from.count)
        } else if ["g_frame", "g_global", "inj.weight", "inj.bias", "target_rms"].contains(k) {
            k = "block." + k
        } else {
            return nil
        }
        // Dense heads: the transformer lives under `trunk`.
        for head in ["ray_head.", "depth_head."] where k.hasPrefix(head) {
            let rest = String(k.dropFirst(head.count))
            if rest.hasPrefix("proj_in.") || rest.hasPrefix("blocks.") || rest.hasPrefix("norm.") { k = head + "trunk." + rest }
        }
        var parts = k.split(separator: ".").map(String.init)
        if parts.count >= 4, parts[0] == "depth_head", parts[1] == "upsample_blocks", let stage = Int(parts[2]), let item = Int(parts[3]) {
            // upsample_blocks.i.0.{0,1}: ConvTranspose2d, Conv2d; upsample_blocks.i.j.layers.{0,2,3,5}: residual blocks
            if item == 0, parts.count == 6 {
                parts = ["depth_head", "upsample", "\(stage)", parts[4] == "0" ? "up" : "conv", parts[5]]
            } else if item >= 1, parts.count == 7, parts[4] == "layers" {
                let names = ["0": "norm1", "2": "conv1", "3": "norm2", "5": "conv2"]
                guard let name = names[parts[5]] else { return nil }
                parts = ["depth_head", "upsample", "\(stage)", "res", "\(item - 1)", name, parts[6]]
            } else {
                return nil
            }
        } else if parts.count == 4, parts[0] == "depth_head", parts[1] == "output_block" {
            guard let name = ["0": "out_conv1", "2": "out_conv2"][parts[2]] else { return nil }
            parts = ["depth_head", name, parts[3]]
        } else if parts.count == 4, parts[0] == "camera_head", parts[1] == "mlp" {
            guard let name = ["0": "norm", "1": "fc1", "3": "fc2"][parts[2]] else { return nil }
            parts = ["camera_head", name, parts[3]]
        }
        return parts.joined(separator: ".")
    }

    /// PyTorch convolution kernels to MLX layout: Conv2d `(O, I, kh, kw)` -> `(O, kh, kw, I)`, ConvTranspose2d
    /// `(I, O, kh, kw)` -> `(O, kh, kw, I)`.
    public static func permutation(_ name: String, shape: [Int]) -> [Int]? {
        guard name.hasSuffix(".weight"), shape.count == 4 else { return nil }
        return name.hasSuffix(".up.weight") ? [1, 2, 3, 0] : [0, 2, 3, 1]
    }

    /// Load-time mapping: rename to the graph and reorder convolution kernels; nil drops the tensor.
    public static func load(_ key: String, _ value: MLXArray) -> (String, MLXArray)? {
        guard let name = mappedName(key) else { return nil }
        return (name, permutation(name, shape: value.shape).map { value.transposed(axes: $0) } ?? value)
    }

    /// Get stores FP16 only (the 16-bit weights are 0.23 GB, so Arsenal offers no 8- or 4-bit tier).
    public static func eligible(_ name: String, _ shape: [Int]) -> Bool { false }
}
