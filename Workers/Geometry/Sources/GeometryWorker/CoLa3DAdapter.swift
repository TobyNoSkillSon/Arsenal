// SPDX-License-Identifier: MIT
import Foundation
import IntegrationKit
import MLX
import MLXCoLa3D
import MLXTrellis
import ModelPrecision
import ArsenalWire

/// CoLa3D (Free mode, q8): one background-removed picture of a scene → one mesh per object in a shared frame, written as
/// one GLB with a node per object. TRELLIS.2's modules run CoLa3D's fine-tuned weights; Utonia and the decomposition
/// head are new. Everything runs FP16 (the maker's FP32 checkpoints are cast once at Get).
public final class CoLa3DAdapter: NativeModel {
    public let architecture = "cola3d"
    public let operations: Set<String> = ["image_to_3d"]
    public var peakBytes: Int { Memory.peakMemory }
    private var banks: [String: TrellisWeights] = [:]
    private var engine: CoLa3DEngine?
    private var lab = false
    public var parameters: [String: MLXArray] {
        var all: [String: MLXArray] = [:]
        for (component, bank) in banks { for (name, value) in bank.checkpointParameters { all[component + "." + name] = value } }
        return all
    }
    public init() {}

    /// Pinned maker checkpoints → converted file (`ckpts/<stem>.safetensors`) and the spec component it must match.
    public static let checkpoints = [
        "cola3d_free_q8.pt": "head", "ss_flow_q8.pt": "struct_flow", "slat_flow_q8.pt": "shape_flow", "geometry_decoder.pt": "geometry_dec"
    ]
    /// `[[asset]]` id → its `into` folder.
    public static let components = [
        "cola3d-dinov3": "components/cola3d-dinov3", "cola3d-structure-decoder": "components/cola3d-structure-decoder",
        "cola3d-utonia": "components/cola3d-utonia", "cola3d-trellis2-pipeline": "components/cola3d-trellis2-pipeline"
    ]
    /// TRELLIS.2's pipeline.json (latent normalization, sampler settings), a pinned asset Get copies into the weights.
    public static let pipelineFile = "components/cola3d-trellis2-pipeline/pipeline.json"
    /// Every file Load reads, relative to the weights snapshot. Load reads nothing from the model folder: the catalog
    /// ships only the folder's recipe files (CatalogShipping.files), never runtime data.
    public static var weightFiles: [String] { [pipelineFile] + CoLa3DSpec.files.keys.sorted().map { CoLa3DSpec.files[$0]! } }
    public static let folderFiles: [String] = []
    /// Buffers the maker's checkpoints carry that Load recomputes (checked at conversion where they are constants).
    static func dropped(_ component: String, _ key: String) -> Bool {
        (component == "struct_flow" && key == "rope_phases") || (component == "utonia" && (key.hasSuffix(".attn.rope.inv_freq") || key == "embedding.mask_token"))
    }

    /// FP16 copy of one FP32 tensor. The archive reader caps one read at 256 MiB and the geometry decoder's FP32 kernels
    /// reach 453 MB, so a large contiguous tensor is read in row blocks along its first dimension.
    static func halfTensor(_ archive: TorchCheckpoint, _ tensor: TorchCheckpoint.Tensor, blockBytes: Int = 128 << 20) throws -> MLXArray {
        let total = tensor.shape.reduce(1, *) * 4
        guard total > blockBytes, tensor.shape.count > 1, tensor.shape[0] > 1 else { return try archive.array(tensor).asType(.float16, stream: .cpu) }
        let rowElements = tensor.shape.dropFirst().reduce(1, *)
        let rowsPerBlock = Swift.max(1, blockBytes / (rowElements * 4))
        var blocks: [MLXArray] = []
        var row = 0
        while row < tensor.shape[0] {
            let count = Swift.min(rowsPerBlock, tensor.shape[0] - row)
            let part = TorchCheckpoint.Tensor(
                storage: tensor.storage, dtype: tensor.dtype, offset: tensor.offset + row * tensor.stride[0], shape: [count] + Array(tensor.shape.dropFirst()),
                stride: tensor.stride)
            let block = try archive.array(part).asType(.float16, stream: .cpu)
            eval(block); blocks.append(block); row += count
        }
        return MLX.concatenated(blocks, axis: 0, stream: .cpu)
    }

    /// Reads one torch archive opcode by opcode (never executed), keeps the spec's tensors and stores them FP16.
    static func convertCheckpoint(_ url: URL, statePath: [String], component: String, stripPrefix: String, to output: URL, cancellation: NativeCancellation) throws {
        let spec = CoLa3DSpec(lab: false).components[component]!
        let archive = try TorchCheckpoint(url)
        let tensors = try archive.tensors(at: statePath)
        var kept: [String: TorchCheckpoint.Tensor] = [:]
        for (raw, tensor) in tensors {
            let key = raw.hasPrefix(stripPrefix) ? String(raw.dropFirst(stripPrefix.count)) : raw
            if dropped(component, key) {
                if key.hasSuffix(".attn.rope.inv_freq") {
                    let value = try archive.array(tensor).asType(.float32).asArray(Float.self), chunk = value.count * 2
                    let expected = (0..<value.count).map { Float(1 / Foundation.pow(10.0, Double(2 * $0) / Double(chunk))) }
                    guard zip(value, expected).allSatisfy({ Swift.abs($0 - $1) <= 1e-6 * Swift.max(1, Swift.abs($1)) }) else {
                        throw PrecisionError("Utonia RoPE frequencies differ from base 10: " + key)
                    }
                }
                continue
            }
            kept[key] = tensor
        }
        let missing = Set(spec.keys).subtracting(kept.keys), unused = Set(kept.keys).subtracting(spec.keys)
        guard missing.isEmpty, unused.isEmpty else {
            throw PrecisionError("CoLa3D \(component) checkpoint layout differs: missing \(missing.sorted().prefix(4)), unused \(unused.sorted().prefix(4))")
        }
        try FileManager.default.createDirectory(at: output.deletingLastPathComponent(), withIntermediateDirectories: true)
        let writer = try TensorWriter(output)
        for key in kept.keys.sorted() {
            try autoreleasepool {
                try cancellation.check()
                let tensor = kept[key]!
                guard tensor.shape == spec[key]! else { throw PrecisionError("CoLa3D \(component) \(key): shape \(tensor.shape), expected \(spec[key]!)") }
                guard tensor.dtype == .float32 else { throw PrecisionError("CoLa3D expects FP32 checkpoints; \(key) is \(tensor.dtype)") }
                let half = try halfTensor(archive, tensor)
                guard !MLX.any(.!MLX.isFinite(half, stream: .cpu), stream: .cpu).item(Bool.self) else { throw PrecisionError("CoLa3D tensor overflows FP16: " + key) }
                eval(half); try writer.append(key, half)
            }
            Memory.clearCache()
        }
        try writer.finish()
    }

    /// Get: the four maker checkpoints and Utonia's encoder FP32 → FP16; DINOv3 and TRELLIS's structure decoder cast as
    /// trellis2-4b casts them. FP16 only (every component runs FP16).
    public static var conversion: NativeConversion {
        NativeConversion(recipe: "cast:geometry-cola3d-v1") { context, cancellation in
            guard context.precision == "fp16" else { throw PrecisionError("CoLa3D ships FP16 only") }
            for path in try NativeConversionContext.files(in: context.source) {
                try cancellation.check()
                let name = URL(fileURLWithPath: path).lastPathComponent
                if StoredNames.reserved.contains(name) { continue }
                let input = context.source.appendingPathComponent(path)
                if let component = checkpoints[name] {
                    let stem = (name as NSString).deletingPathExtension
                    try convertCheckpoint(
                        input, statePath: [], component: component, stripPrefix: "",
                        to: context.destination.appendingPathComponent("ckpts/" + stem + ".safetensors"), cancellation: cancellation)
                } else {
                    let output = context.destination.appendingPathComponent(path)
                    try FileManager.default.createDirectory(at: output.deletingLastPathComponent(), withIntermediateDirectories: true)
                    try FileManager.default.copyItem(at: input, to: output)
                }
            }
            for (id, directory) in components.sorted(by: { $0.key < $1.key }) {
                guard !FileManager.default.fileExists(atPath: context.destination.appendingPathComponent(directory).path) else { continue }
                guard let asset = context.assets[id] else { throw PrecisionError("Missing component asset " + id) }
                if id == "cola3d-utonia" {
                    try convertCheckpoint(
                        asset.appendingPathComponent("utonia.pth"), statePath: ["state_dict"], component: "utonia", stripPrefix: "",
                        to: context.destination.appendingPathComponent(directory + "/utonia.safetensors"), cancellation: cancellation)
                } else {
                    try context.convertTree(from: asset, into: directory, cancellation: cancellation, eligible: TrellisWeights.eligible)
                }
            }
            return try context.receipt(cancellation: cancellation)
        }
    }

    public func load(_ context: NativeLoadContext, cancellation: NativeCancellation) throws {
        try cancellation.check()
        guard context.precision == "fp16" else { throw WorkerFailure(code: "invalid_request", message: "CoLa3D runs FP16 only.") }
        lab = context.randomWeights && context.config["full_inventory"]?.bool != true
        let spec = CoLa3DSpec(lab: lab)
        // Read first, before any bank: the lab layout uses unit normalization and default sampler settings.
        var pipeline: [String: Any] = [:]
        if !context.randomWeights {
            let file = context.weights.appendingPathComponent(Self.pipelineFile)
            guard let data = try? Data(contentsOf: file), let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw WorkerFailure(code: "missing_asset", message: "Missing converted CoLa3D component: " + Self.pipelineFile + ". Get CoLa3D again.")
            }
            pipeline = json
        }
        for (index, component) in spec.components.keys.sorted().enumerated() {
            try cancellation.check()
            let bank = TrellisWeights(shapes: spec.components[component]!)
            banks[component] = bank
            if context.randomWeights {
                if lab { try bank.initializeLab(precision: context.precision, seed: UInt64(201 + index)) } else { try NativeParameters.initializeRandom(bank) }
            } else {
                let file = context.weights.appendingPathComponent(CoLa3DSpec.files[component]!)
                guard FileManager.default.fileExists(atPath: file.path) else {
                    throw WorkerFailure(code: "missing_asset", message: "Missing converted CoLa3D component: " + CoLa3DSpec.files[component]!)
                }
                try bank.load(archives: [file], precision: context.precision, cancellation: cancellation)
            }
        }
        if context.randomWeights && !lab { return }
        engine = try CoLa3DEngine(banks: banks, spec: spec, pipeline: pipeline)
        try NativeParameters.requireHalf(parameters); try cancellation.check()
    }

    public func run(_ operation: String, input: JSONObject, cancellation: NativeCancellation, emit: (WireFrame) throws -> Void) throws -> JSONObject {
        guard operation == "image_to_3d", let engine else { throw WorkerFailure(code: "not_loaded", message: "Load CoLa3D before decomposing a scene.") }
        guard let path = input["image"]?.object?["path"]?.string, let output = input["out_dir"]?.string else {
            throw WorkerFailure(code: "invalid_request", message: "image_to_3d requires an RGBA image and output directory.")
        }
        func integer(_ key: String, _ fallback: Int, _ range: ClosedRange<Int>) throws -> Int {
            guard let value = input[key] else { return fallback }
            guard let number = value.number, number.isFinite, number.rounded(.towardZero) == number, number >= Double(range.lowerBound),
                number <= Double(range.upperBound)
            else { throw WorkerFailure(code: "invalid_request", message: "CoLa3D \(key) must be an integer in \(range).") }
            return Int(number)
        }
        let steps = try integer("steps", 12, 1...100)
        let seed = UInt64(try integer("seed", 42, 0...4294967295))
        let targetFaces = try integer("target_faces", 300_000, 1000...2_000_000)
        try cancellation.check()
        let pixels = try CoLa3DImage.pixels(try NativeMedia.image(URL(fileURLWithPath: path)), size: lab ? 32 : 512)
        let stages = 8
        var stage = 0
        func progress(_ message: String) {
            stage = Swift.min(stage + 1, stages)
            try? emit(
                .json([
                    "event": "progress", "message": .string(message), "label": .string(String(message.prefix(128))), "step": .number(Double(stage)),
                    "total": .number(Double(stages))
                ]))
        }
        let scene = try engine.generate(pixels: pixels, steps: steps, seed: seed, cancellation: cancellation, log: progress)
        progress("Simplifying objects")
        let objects = try CoLa3DEngine.simplify(scene.objects, totalFaces: targetFaces, checkpoint: { try cancellation.check() })
            .map { (vertices: SceneExport.yUp($0.vertices), faces: $0.faces) }
        try cancellation.check()
        let root = URL(fileURLWithPath: output), glb = root.appendingPathComponent("scene.glb"), preview = root.appendingPathComponent("preview.png")
        try SceneExport.glb(objects).write(to: glb)
        try SceneExport.preview(objects).write(to: preview)
        try cancellation.check()
        var mesh = try NativeMedia.file(glb, root: root, mime: "model/gltf-binary", id: "mesh")
        mesh["label"] = .string("Scene, \(objects.count) objects"); mesh["order"] = .number(0)
        var image = try NativeMedia.file(preview, root: root, mime: "image/png", id: "preview")
        image["label"] = .string("Preview"); image["order"] = .number(1)
        return ["files": [.object(mesh), .object(image)], "objects": .number(Double(objects.count))]
    }

    public func unload() { engine = nil; banks.removeAll(); Memory.clearCache() }
}
