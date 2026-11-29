// SPDX-License-Identifier: MIT
// Default-suite checks for Z-Image Turbo and NitroFusion 2: host math, checkpoint key mapping, request contract and
// the runner's dispatch. No MLX array is evaluated here (modules are built, their parameter names read).
import Foundation
import MLX
import Testing
@testable import FluxWorker
@testable import ZImage

func useZImageMetallib() {
    guard let path = ProcessInfo.processInfo.environment["ARSENAL_MLX_METALLIB"] else { return }
    objc_sync_enter(ProcessInfo.processInfo)
    defer { objc_sync_exit(ProcessInfo.processInfo) }
    if GPU.metallib?.path != path { GPU.metallib = URL(fileURLWithPath: path) }
}

@Suite struct ZImageSchedules {
    /// diffusers 0.42.1 FlowMatchEulerDiscreteScheduler(shift).set_timesteps(sigmas=…) and ZImagePipeline's
    /// (1000 − t) / 1000, captured in float32 (lab/scripts/sched_ref.py).
    static let diffusers: [String: (sigmas: [Float], time: [Float])] = [
        "turbo-8": (
            [1, 0.954545438, 0.899999976, 0.833333313, 0.75, 0.642857134, 0.5, 0.300000012, 0],
            [0, 0.0454545915, 0.100000001, 0.166666687, 0.25, 0.357142895, 0.5, 0.699999988]
        ),
        "turbo-4": ([1, 0.899999976, 0.75, 0.5, 0], [0, 0.100000001, 0.25, 0.5]),
        "turbo-1": ([1, 0], [0]),
        "nitrofusion2-1": ([1, 0], [0]),
        "nitrofusion2-2": ([1, 0.857142866, 0], [0, 0.142857119]),
        "nitrofusion2-3": ([1, 0.941176474, 0.800000012, 0], [0, 0.0588235483, 0.200000003]),
        "nitrofusion2-4": ([1, 0.964285731, 0.899999976, 0.75, 0], [0, 0.0357142948, 0.100000001, 0.25])
    ]

    @Test(arguments: Array(diffusers.keys).sorted())
    func matchesDiffusers(_ key: String) throws {
        let parts = key.split(separator: "-"), steps = Int(parts.last!)!
        let variant = key.hasPrefix("turbo") ? ZImageVariant.turbo : .nitroFusion2
        let expected = try #require(Self.diffusers[key])
        let sigmas = ZImageSchedule.sigmas(steps: steps, shift: variant.shift(steps: steps))
        #expect(sigmas.count == steps + 1 && sigmas.first == 1 && sigmas.last == 0)
        for (a, b) in zip(sigmas, expected.sigmas) { #expect(abs(a - b) <= b.ulp, "\(key) sigma \(a) vs \(b)") }
        for (s, t) in zip(sigmas, expected.time) { #expect(abs(ZImageSchedule.time(s) - t) <= 2 * Float(1).ulp, "\(key) time \(s) vs \(t)") }
    }

    @Test func variantsCarryTheirMakersDefaults() {
        #expect(ZImageVariant.turbo.defaultSteps == 8 && ZImageVariant.turbo.steps == 1...50)
        #expect(ZImageVariant.nitroFusion2.defaultSteps == 2 && ZImageVariant.nitroFusion2.steps == 1...4)
        #expect((1...8).allSatisfy { ZImageVariant.turbo.shift(steps: $0) == 3 })
        #expect([1, 2, 3, 4].map { ZImageVariant.nitroFusion2.shift(steps: $0) } == [3, 6, 8, 9])
        // NitroFusion 2's inference.py LORA_SCALES: the de-distillation LoRA on early steps, never on the last.
        #expect(ZImageVariant.nitroFusion2.loraScales(steps: 2) == [0.5, 0])
        #expect(ZImageVariant.nitroFusion2.loraScales(steps: 1) == [0] && ZImageVariant.nitroFusion2.loraScales(steps: 4) == [0.5, 0.6, 0.7, 0])
        #expect(ZImageVariant.turbo.loraScales(steps: 8).allSatisfy { $0 == 0 })
        #expect(ZImageVariant(rawValue: "z-image-turbo") == .turbo && ZImageVariant(rawValue: "nitrofusion2") == .nitroFusion2)
    }
}

@Suite struct ZImagePositionRules {
    @Test func padsToMultiplesOf32() {
        #expect(ZImagePositions.padded(1) == 32 && ZImagePositions.padded(32) == 32 && ZImagePositions.padded(33) == 64 && ZImagePositions.padded(0) == 0)
    }

    /// diffusers patchify_and_embed: caption (1 + i, 0, 0) over the padded caption; image (cap + 1, row, column), then
    /// zeros for image padding.
    @Test func idsFollowDiffusers() {
        let cap = ZImagePositions.captionIDs(37)
        #expect(cap.count == 64 && cap[0] == [1, 0, 0] && cap[63] == [64, 0, 0])
        let image = ZImagePositions.imageIDs(gridH: 3, gridW: 5, captionPadded: 64)
        #expect(image.count == 32 && image[0] == [65, 0, 0] && image[7] == [65, 1, 2] && image[14] == [65, 2, 4] && image[15] == [0, 0, 0])
        #expect(ZImagePositions.imageIDs(gridH: 64, gridW: 64, captionPadded: 96).count == 4096)
    }

    @Test func ropeTablesUseThreeAxes() {
        let (cos, sin) = ZImageRope.tables([[0, 0, 0], [1, 2, 3]], axes: [32, 48, 48], theta: 256)
        #expect(cos.count == 2 * 64 && sin.count == 2 * 64)
        #expect(cos[0..<64].allSatisfy { $0 == 1 } && sin[0..<64].allSatisfy { $0 == 0 })
        // Row 1: axis 0 columns 0..<16 at p = 1, axis 1 columns 16..<40 at p = 2, axis 2 columns 40..<64 at p = 3.
        #expect(cos[64] == Foundation.cos(Float(1)) && cos[64 + 16] == Foundation.cos(Float(2)) && cos[64 + 40] == Foundation.cos(Float(3)))
        #expect(abs(sin[64 + 1] - Foundation.sin(Float(1 / Foundation.pow(256.0, 2.0 / 32)))) < 1e-7)
        #expect(abs(sin[64 + 41] - Foundation.sin(Float(3 / Foundation.pow(256.0, 2.0 / 48)))) < 1e-7)
    }

    @Test func canvasLimits() throws {
        try ZImageCanvas.check(width: 1024, height: 1024)
        try ZImageCanvas.check(width: 256, height: 2048)
        #expect(throws: ZImageError.self) { try ZImageCanvas.check(width: 1000, height: 1024) }
        #expect(throws: ZImageError.self) { try ZImageCanvas.check(width: 4096, height: 1024) }
    }

    @Test func chatTemplateIsQwen3WithThinking() {
        #expect(ZImagePrompt.chatPrompt("A fox") == "<|im_start|>user\nA fox<|im_end|>\n<|im_start|>assistant\n")
        #expect(ZImagePrompt.depth(layers: 36) == 35 && ZImagePrompt.maxLength == 512)
    }
}

/// The release's diffusers checkpoint names (Tongyi-MAI/Z-Image-Turbo, mlx-community/Z-Image-Turbo-bf16 and
/// ChenDY/NitroFusion2 have the same 521 names and shapes): top level, then one block of each kind.
enum ZImageCheckpoint {
    static let top = [
        "all_final_layer.2-1.adaLN_modulation.1.bias", "all_final_layer.2-1.adaLN_modulation.1.weight", "all_final_layer.2-1.linear.bias",
        "all_final_layer.2-1.linear.weight", "all_x_embedder.2-1.bias", "all_x_embedder.2-1.weight", "cap_embedder.0.weight", "cap_embedder.1.bias",
        "cap_embedder.1.weight", "cap_pad_token", "t_embedder.mlp.0.bias", "t_embedder.mlp.0.weight", "t_embedder.mlp.2.bias", "t_embedder.mlp.2.weight",
        "x_pad_token"
    ]
    static let block = [
        "attention.norm_k.weight", "attention.norm_q.weight", "attention.to_k.weight", "attention.to_out.0.weight", "attention.to_q.weight",
        "attention.to_v.weight", "attention_norm1.weight", "attention_norm2.weight", "feed_forward.w1.weight", "feed_forward.w2.weight",
        "feed_forward.w3.weight", "ffn_norm1.weight", "ffn_norm2.weight"
    ]
    static let modulation = ["adaLN_modulation.0.bias", "adaLN_modulation.0.weight"]

    static func names(layers: Int, refiners: Int) -> [String] {
        var out = top
        for i in 0..<refiners { out += block.map { "context_refiner.\(i).\($0)" } }
        for i in 0..<refiners { out += (block + modulation).map { "noise_refiner.\(i).\($0)" } }
        for i in 0..<layers { out += (block + modulation).map { "layers.\(i).\($0)" } }
        return out
    }
}

@Suite struct ZImageWeightMapping {
    @Test func releaseHas521TransformerTensors() {
        #expect(ZImageCheckpoint.names(layers: 30, refiners: 2).count == 521)
    }

    /// Every checkpoint name maps onto exactly one module parameter, and nothing is left over (the strict load).
    @Test func transformerNamesMapOntoTheModule() {
        var c = ZImageTransformerConfig()
        c.dim = 256; c.heads = 2; c.hidden = 64; c.layers = 3; c.refinerLayers = 2; c.capFeatures = 32; c.timestepMid = 16
        let model = ZImageTransformer(c)
        let parameters = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
        let mapped = ZImageCheckpoint.names(layers: 3, refiners: 2).map(ZImageWeights.transformerName)
        #expect(Set(mapped).count == mapped.count)
        #expect(Set(mapped) == Set(parameters.keys))
        #expect(parameters["x_embedder.weight"] == [256, 64] && parameters["final_layer.linear.weight"] == [64, 256])
        #expect(parameters["layers.0.adaLN_modulation.weight"] == [1024, 256] && parameters["final_layer.adaLN_modulation.weight"] == [256, 256])
        #expect(parameters["cap_linear.weight"] == [256, 32] && parameters["cap_pad_token"] == [1, 256])
        #expect(parameters["context_refiner.0.adaLN_modulation.weight"] == nil)
    }

    /// Review fix (11 Nov): two checkpoint keys that rename to one module name crashed the worker in
    /// `Dictionary(uniqueKeysWithValues:)`; the load now refuses them with a ZImageError.
    @Test func collidingRenamedKeysAreRefused() throws {
        let clean = try ZImageWeights.renamed(["all_x_embedder.2-1.weight": 1, "t_embedder.mlp.0.bias": 2], ZImageWeights.transformerName)
        #expect(clean == ["x_embedder.weight": 1, "t_embedder.linear1.bias": 2])
        do {
            _ = try ZImageWeights.renamed(["all_x_embedder.2-1.weight": 1, "x_embedder.weight": 2], ZImageWeights.transformerName)
            Issue.record("two tensors for x_embedder.weight were accepted")
        } catch let error as ZImageError {
            #expect(error.message == "x_embedder.weight appears twice in the checkpoint.")
        }
    }

    @Test func configIsInferredFromShapes() throws {
        let shapes: [String: [Int]] = [
            "all_x_embedder.2-1.weight": [3840, 64], "cap_embedder.1.weight": [3840, 2560], "layers.0.attention.norm_q.weight": [128],
            "layers.0.feed_forward.w1.weight": [10240, 3840], "layers.0.adaLN_modulation.0.weight": [15360, 256], "t_embedder.mlp.0.weight": [1024, 256]
        ]
        var all = shapes
        for name in ZImageCheckpoint.names(layers: 30, refiners: 2) where all[name] == nil { all[name] = [1] }
        let c = try ZImageTransformerConfig.inferred(from: all)
        #expect(c == ZImageTransformerConfig())
        #expect(c.heads == 30 && c.headDim == 128 && c.layers == 30 && c.refinerLayers == 2 && c.hidden == 10240)
        var wrong = all; wrong["all_x_embedder.2-1.weight"] = [3840, 128]
        #expect(throws: ZImageError.self) { try ZImageTransformerConfig.inferred(from: wrong) }
    }

    /// NitroFusion 2's LoRA adapts 270 Linears: q, k, v, out, w1, w2, w3 in every block and adaLN in the 32 modulated ones.
    @Test func loraKeysFindTheirLinears() throws {
        var c = ZImageTransformerConfig()
        c.dim = 256; c.heads = 2; c.hidden = 64; c.capFeatures = 32; c.timestepMid = 16
        let targets = ZImageTransformer(c).adaptable()
        #expect(targets.count == 270)
        let a = try #require(ZImageWeights.loraName("transformer.layers.7.attention.to_out.0.lora_A.weight"))
        #expect(a.path == "layers.7.attention.to_out" && a.isA && targets[a.path] != nil)
        let b = try #require(ZImageWeights.loraName("transformer.noise_refiner.1.adaLN_modulation.0.lora_B.weight"))
        #expect(b.path == "noise_refiner.1.adaLN_modulation" && !b.isA && targets[b.path] != nil)
        #expect(ZImageWeights.loraName("transformer.context_refiner.0.feed_forward.w2.lora_A.weight")?.path == "context_refiner.0.feed_forward.w2")
        #expect(ZImageWeights.loraName("unet.down.lora_A.weight") == nil)
    }

    @Test func textEncoderKeepsThirtyFiveLayers() {
        #expect(ZImageWeights.textEncoderName("model.embed_tokens.weight", depth: 35) == "embed_tokens.weight")
        #expect(ZImageWeights.textEncoderName("model.layers.34.mlp.up_proj.weight", depth: 35) == "layers.34.mlp.up_proj.weight")
        #expect(ZImageWeights.textEncoderName("model.layers.35.mlp.up_proj.weight", depth: 35) == nil)
        #expect(ZImageWeights.textEncoderName("model.norm.weight", depth: 35) == nil && ZImageWeights.textEncoderName("lm_head.weight", depth: 35) == nil)
    }

    @Test func vaeKeepsTheDecoderHalf() {
        #expect(ZImageWeights.vaeName("decoder.mid_block.attentions.0.to_out.0.weight") == "decoder.mid_block.attentions.0.to_out.weight")
        #expect(ZImageWeights.vaeName("decoder.conv_in.weight") == "decoder.conv_in.weight")
        #expect(ZImageWeights.vaeName("encoder.conv_in.weight") == nil)
        let names = Set(ZImageVAE().parameters().flattened().map(\.0))
        #expect(names.count == 138 && names.contains("decoder.conv_in.weight") && names.contains("decoder.up_blocks.3.resnets.2.conv2.bias"))
    }
}

@Suite struct ZImageRequestContract {
    let support = URL(fileURLWithPath: "/private/tmp/zimage-support")
    var job: JSONValue { .string(support.appendingPathComponent("jobs/j").path) }

    @Test func defaultsFollowTheVariant() throws {
        let turbo = try ZImageRequest.parse(["prompt": "x", "out_dir": job], variant: .turbo, support: support, randomSeed: { 9 })
        #expect(turbo.width == 1024 && turbo.height == 1024 && turbo.steps == 8 && turbo.n == 1 && turbo.seed == 9)
        let nitro = try ZImageRequest.parse(["prompt": "x", "out_dir": job, "width": 768, "height": 512], variant: .nitroFusion2, support: support)
        #expect(nitro.steps == 2 && nitro.width == 768 && nitro.height == 512)
    }

    /// `resolution` is not in the folders' schema (review, 8 Nov): the worker refuses it rather than reading it.
    @Test func refusesWhatTheModelsLack() {
        let refused: [JSONObject] = [
            ["guidance": 3], ["negative_prompt": "blur"], ["images": [["path": "/tmp/a.png"]]], ["steps": 5], ["width": 1000], ["width": 4096],
            ["resolution": "768x768"]
        ]
        for extra in refused {
            #expect(throws: WorkerFailure.self) {
                try ZImageRequest.parse(["prompt": "x", "out_dir": job].merging(extra) { _, new in new }, variant: .nitroFusion2, support: support)
            }
        }
        #expect(throws: WorkerFailure.self) { try ZImageRequest.parse(["prompt": " ", "out_dir": job], variant: .turbo, support: support) }
        #expect(throws: WorkerFailure.self) { try ZImageRequest.parse(["prompt": "x", "out_dir": "/tmp/elsewhere"], variant: .turbo, support: support) }
        #expect((try? ZImageRequest.parse(["prompt": "x", "steps": 50, "out_dir": job], variant: .turbo, support: support))?.steps == 50)
    }
}

final class FakeZImage: ZImageEngine {
    let variant: ZImageVariant
    var calls: [(steps: Int, seed: UInt64, width: Int, height: Int)] = []
    init(_ variant: ZImageVariant) { self.variant = variant }
    func image(prompt: String, width: Int, height: Int, steps: Int, seed: UInt64, step: (Int, Int) throws -> Void) throws -> (pixels: [UInt8], width: Int, height: Int) {
        calls.append((steps, seed, width, height))
        for i in 1...steps { try step(i, steps) }
        return ((0..<(width * height * 3)).map { UInt8(truncatingIfNeeded: $0) }, width, height)
    }
}

final class NoKlein: ImageEngine {
    func image(prompt: String, width: Int, height: Int, steps: Int, seed: UInt64, step: (Int, Int) throws -> Void) throws -> (pixels: [UInt8], width: Int, height: Int) {
        Issue.record("FLUX.2 Klein ran for a Z-Image folder")
        return ([], width, height)
    }
}

@Suite(.serialized) struct ZImageWire {
    init() { useZImageMetallib() }

    /// Only absent files are missing_weights (Get fixes them); a checkpoint that does not match is an engine error.
    @Test func onlyAbsentFilesAreMissingWeights() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("zimage-errors-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let assets: JSONValue = [ZImageServing.textEncoderAsset: .string(root.path), ZImageServing.vaeAsset: .string(root.path)]
        for (error, code) in [(ZImageError("gone", missingWeights: true), "missing_weights"), (ZImageError("Transformer weights do not match"), nil)] {
            let jobs = Jobs()
            _ = jobs.admit(1)
            // The pipe outlives the runner: a released read end turns the wire's first write into SIGPIPE.
            let pipe = Pipe()
            let runner = Runner(wire: WorkerChannel(output: pipe.fileHandleForWriting), jobs: jobs, loader: { _ in NoKlein() })
            runner.zImageLoader = { _, _, _, _, _ in throw error }
            defer { withExtendedLifetime(pipe) {} }
            let request: JSONObject = ["id": 1, "op": "load", "dtype": "bf16", "weights_dir": .string(root.path), "assets": assets, "config": ["architecture": "z-image-turbo"]]
            do {
                _ = try runner.run(request)
                Issue.record("load should fail")
            } catch let failure as WorkerFailure {
                #expect(failure.code == code && code != nil)
            } catch let other as ZImageError {
                #expect(code == nil && other.message == error.message)
            }
        }
    }

    @Test(arguments: ZImageVariant.allCases)
    func architectureSelectsZImageAndReadsAssets(_ variant: ZImageVariant) throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("zimage-wire-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let weights = root.appendingPathComponent("weights"), text = root.appendingPathComponent("asset-te"), vae = root.appendingPathComponent("asset-vae")
        for dir in [weights, text, vae] { try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true) }
        let support = root.appendingPathComponent("support")
        let pipe = Pipe(), jobs = Jobs(), engine = FakeZImage(variant)
        let runner = Runner(wire: WorkerChannel(output: pipe.fileHandleForWriting), jobs: jobs, support: support, loader: { _ in NoKlein() })
        var seen: (ZImageVariant, URL, URL, URL)?
        runner.zImageLoader = { v, snapshot, t, a, _ in
            seen = (v, snapshot, t, a); return engine
        }
        for id in 1...6 { _ = jobs.admit(Double(id)) }
        let config: JSONValue = ["architecture": .string(variant.rawValue)]
        let assets: JSONValue = [ZImageServing.textEncoderAsset: .string(text.path), ZImageServing.vaeAsset: .string(vae.path)]
        // Missing weights name the model being loaded, not FLUX.2 Klein (review, 8 Nov).
        let absent = root.appendingPathComponent("absent").path
        #expect(
            throws: WorkerFailure(code: "missing_weights", message: "Weights are not installed; call arsenal_download(model: \(variant.rawValue)) through MCP.")
        ) {
            try runner.run(["id": 1, "op": "load", "dtype": "bf16", "weights_dir": .string(absent), "assets": assets, "config": config])
        }
        #expect(throws: WorkerFailure.self) { // FP16 is not offered
            try runner.run(["id": 1, "op": "load", "dtype": "fp16", "weights_dir": .string(weights.path), "assets": assets, "config": config])
        }
        #expect(throws: WorkerFailure.self) { // the shared assets are required
            try runner.run(["id": 2, "op": "load", "dtype": "bf16", "weights_dir": .string(weights.path), "config": config])
        }
        // config.assets is the compatibility fallback (RUNNERS.md).
        let fallback: JSONValue = ["architecture": .string(variant.rawValue), "assets": assets]
        #expect(try runner.run(["id": 3, "op": "load", "dtype": "bf16", "weights_dir": .string(weights.path), "config": fallback]) == false)
        #expect(seen?.0 == variant && seen?.2.path == text.resolvingSymlinksInPath().path && seen?.3.path == vae.resolvingSymlinksInPath().path)
        #expect(runner.zImage != nil && runner.engine == nil && runner.flux3 == nil && runner.status()["model"] == .string(variant.rawValue))
        let out = support.appendingPathComponent("jobs/j1")
        _ = try runner.run(["id": 4, "op": "generate", "prompt": "p", "width": 256, "height": 512, "n": 2, "seed": 7, "out_dir": .string(out.path)])
        #expect(throws: WorkerFailure.self) { try runner.run(["id": 5, "op": "edit", "prompt": "q", "out_dir": .string(out.path)]) }
        #expect(try runner.run(["id": 6, "op": "unload"]) == true)
        #expect(engine.calls.count == 2 && engine.calls[0].steps == variant.defaultSteps && engine.calls[0].seed == 7 && engine.calls[1].seed == 8)
        #expect(engine.calls[0].width == 256 && engine.calls[0].height == 512)
        try pipe.fileHandleForWriting.close()
        let sent = try Frames.decode(pipe.fileHandleForReading.readDataToEndOfFile())
        let generated = try #require(sent.first { $0["id"]?.number == 4 && $0["ok"]?.bool == true })
        let files = try #require(generated["files"]?.array)
        #expect(files.count == 2 && files.allSatisfy { $0["mime"] == "image/png" && $0["width"]?.number == 256 && $0["height"]?.number == 512 })
        #expect(files.allSatisfy { FileManager.default.fileExists(atPath: $0["path"]?.string ?? "") })
    }
}
