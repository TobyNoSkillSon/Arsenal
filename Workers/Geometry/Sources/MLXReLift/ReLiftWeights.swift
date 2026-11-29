// SPDX-License-Identifier: MIT
// Released checkpoint names -> the MLX graphs. Get stores the PyTorch names and layouts (cast to FP16); Load renames,
// reorders convolution kernels to (O, kh, kw, I) and flattens the layer scales.
import Foundation
import MLX

public enum ReLiftWeights {
    /// `alltracker.pth` (`model`): 236 tensors, 16,479,010 values. `released_checkpoint.pt` (`state_dict`): 154 tensors,
    /// 19,145,100 values.
    public static let trackerTensorCount = 236
    public static let correctorTensorCount = 154

    /// AllTracker (`Net(16)` state dict) name -> `AllTrackerNetwork` path; nil for a name outside the released graph.
    public static func trackerName(_ key: String) -> String? {
        let parts = key.split(separator: ".").map(String.init)
        guard let head = parts.first else { return nil }
        func cnBlock(_ rest: [String], prefix: String) -> String? {
            if rest == ["layer_scale"] { return prefix + "layer_scale" }
            guard rest.count == 3, rest[0] == "block", let name = ["0": "dwconv", "2": "norm", "3": "fc1", "5": "fc2"][rest[1]] else { return nil }
            return prefix + name + "." + rest[2]
        }
        switch head {
        case "time_emb":
            return parts.count == 1 ? "time_emb" : nil
        case "dot_conv":
            return parts.count == 2 ? key : nil
        case "cnn":
            guard parts.count >= 5, parts[1] == "features", let stage = Int(parts[2]), let item = Int(parts[3]) else { return nil }
            let rest = Array(parts[4...])
            switch stage {
            case 0:
                guard rest.count == 1, let name = ["0": "conv", "1": "norm"][parts[3]] else { return nil }
                return "encoder.stem.\(name).\(rest[0])"
            case 1, 3, 5:
                return cnBlock(rest, prefix: "encoder.stages.\(stage / 2).blocks.\(item).")
            case 2, 4:
                guard rest.count == 1, let name = ["0": "norm", "1": "conv"][parts[3]] else { return nil }
                return "encoder.downs.\(stage / 2 - 1).\(name).\(rest[0])"
            default:
                return nil
            }
        case "flow_head", "visconf_head", "upsample_weight":
            guard parts.count == 3, let name = ["0": "conv1", "2": "conv2"][parts[1]] else { return nil }
            return "\(head).\(name).\(parts[2])"
        case "update_block":
            guard parts.count >= 3 else { return nil }
            switch parts[1] {
            case "motion_encoder":
                guard parts.count == 4, ["convc1", "convc2", "convf1", "convf2", "conv"].contains(parts[2]) else { return nil }
                return key
            case "compressor", "final_conv":
                return parts.count == 3 ? key : nil
            case "refine":
                guard parts.count >= 4, let index = Int(parts[2]) else { return nil }
                let rest = Array(parts[3...])
                if index % 2 == 1 { return cnBlock(rest, prefix: "update_block.space.\(index / 2).") }
                let prefix = "update_block.time.\(index / 2)."
                if rest == ["layer_scale"] { return prefix + "layer_scale" }
                if rest.count == 4, rest[0] == "block", rest[1] == "attn", ["to_q", "to_kv", "to_out"].contains(rest[2]) { return prefix + "attn." + rest[2] + "." + rest[3] }
                if rest.count == 4, rest[0] == "block", rest[1] == "mlp", ["fc1", "fc2"].contains(rest[2]) { return prefix + rest[2] + "." + rest[3] }
                return nil
            default:
                return nil
            }
        default:
            return nil
        }
    }

    /// Corrector (`state_dict`) name -> `ReLiftCorrector` path.
    public static func correctorName(_ key: String) -> String? {
        let parts = key.split(separator: ".").map(String.init)
        switch parts.first {
        case "embed", "norm", "head":
            return parts.count == 2 ? key : nil
        case "point":
            guard parts.count == 3, let name = ["0": "fc1", "2": "fc2"][parts[1]] else { return nil }
            return "point.\(name).\(parts[2])"
        case "blocks":
            guard parts.count >= 4, Int(parts[1]) != nil else { return nil }
            let prefix = "blocks.\(parts[1])."
            if parts.count == 4, ["n1", "n2", "n3"].contains(parts[2]) { return key }
            if parts.count == 5, ["time", "space"].contains(parts[2]), ["qkv", "out"].contains(parts[3]) { return key }
            if parts.count == 5, parts[2] == "mlp", let name = ["0": "fc1", "2": "fc2"][parts[3]] { return prefix + "mlp.\(name).\(parts[4])" }
            return nil
        default:
            return nil
        }
    }

    /// Load-time mapping of an AllTracker tensor: rename, Conv2d `(O, I, kh, kw)` -> `(O, kh, kw, I)`, layer scales
    /// `(C, 1[, 1])` -> `(C)`.
    public static func loadTracker(_ key: String, _ value: MLXArray) -> (String, MLXArray)? {
        guard let name = trackerName(key) else { return nil }
        if name.hasSuffix("layer_scale") { return (name, value.reshaped([value.dim(0)])) }
        if value.ndim == 4 { return (name, value.transposed(0, 2, 3, 1)) }
        return (name, value)
    }

    /// The shape `loadTracker` gives a checkpoint tensor.
    public static func trackerShape(_ name: String, _ shape: [Int]) -> [Int] {
        if name.hasSuffix("layer_scale") { return [shape[0]] }
        if shape.count == 4 { return [shape[0], shape[2], shape[3], shape[1]] }
        return shape
    }

    public static func loadCorrector(_ key: String, _ value: MLXArray) -> (String, MLXArray)? {
        correctorName(key).map { ($0, value) }
    }

    /// Get stores FP16 only: both networks are under 40 MB at 16-bit.
    public static func eligible(_ name: String, _ shape: [Int]) -> Bool { false }
}
