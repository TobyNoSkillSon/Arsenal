// SPDX-License-Identifier: MIT
// Z-Image Turbo and NitroFusion 2 on the flux worker: a model folder whose `architecture` is `z-image-turbo` or
// `nitrofusion2` loads ZImage's pipeline. The transformer comes from the model's snapshot; the Qwen3-4B text encoder
// with its tokenizer and the VAE come from two shared assets (load `assets`: asset id → verified directory).
// Op: generate (text to image).
import CryptoKit
import Flux2Klein
import Foundation
import MLX
import ZImage

enum ZImageServing {
    static let textEncoderAsset = "qwen3-4b-text-encoder"
    static let vaeAsset = "z-image-vae"
    static func variant(_ architecture: String?) -> ZImageVariant? { architecture.flatMap(ZImageVariant.init(rawValue:)) }

    /// Asset directories from the load request: top-level `assets`, with `config.assets` as the fallback (RUNNERS.md).
    static func assets(_ r: JSONObject) throws -> (textEncoder: URL, vae: URL) {
        func directory(_ id: String) throws -> URL {
            guard let path = r["assets"]?[id]?.string ?? r["config"]?["assets"]?[id]?.string, path.hasPrefix("/") else {
                throw WorkerFailure(code: "missing_weights", message: "The shared \(id) files are not installed; run Get again.")
            }
            return URL(fileURLWithPath: path).resolvingSymlinksInPath()
        }
        return (try directory(textEncoderAsset), try directory(vaeAsset))
    }
}

/// What the runner needs from the Z-Image engine; the real one is `ZImagePipeline`, tests use a fake.
protocol ZImageEngine: AnyObject {
    var variant: ZImageVariant { get }
    func image(prompt: String, width: Int, height: Int, steps: Int, seed: UInt64, step: (Int, Int) throws -> Void) throws -> (pixels: [UInt8], width: Int, height: Int)
}

extension ZImagePipeline: ZImageEngine {
    func image(prompt: String, width: Int, height: Int, steps: Int, seed: UInt64, step: (Int, Int) throws -> Void) throws -> (pixels: [UInt8], width: Int, height: Int) {
        let out = try generate(prompt: prompt, width: width, height: height, steps: steps, seed: seed, step: step)
        return (out.pixels, out.width, out.height)
    }
}

/// The request contract of the folders' ops/generate.input.json, rechecked at the worker.
struct ZImageRequest: Equatable {
    var prompt: String, width: Int, height: Int, steps: Int, n: Int, seed: UInt32, outDir: URL

    static func parse(_ r: JSONObject, variant: ZImageVariant, support: URL, randomSeed: () -> UInt32 = { UInt32.random(in: 0...UInt32.max) }) throws -> ZImageRequest {
        func invalid(_ message: String) -> WorkerFailure { ImageRequest.invalid(message) }
        guard let prompt = r["prompt"]?.string, !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, prompt.count <= 32768 else {
            throw invalid("prompt must contain 1 to 32768 characters.")
        }
        for key in ["guidance", "negative_prompt", "images"] where r[key] != nil {
            throw invalid("\(variant.title) is distilled: it takes a prompt, size, steps and seed, without guidance, a negative prompt or images.")
        }
        // The folders' schema declares width and height only (additionalProperties false); refuse what it does not declare.
        if r["resolution"] != nil { throw invalid("Use width and height (multiples of 16) for \(variant.title).") }
        let range = ZImageCanvas.minSide...ZImageCanvas.maxSide
        let width = try ImageRequest.integer(r, "width", default: 1024, range), height = try ImageRequest.integer(r, "height", default: 1024, range)
        guard width % 16 == 0, height % 16 == 0 else { throw invalid("Width and height must be multiples of 16.") }
        let steps = try ImageRequest.integer(r, "steps", default: variant.defaultSteps, variant.steps)
        let n = try ImageRequest.integer(r, "n", default: 1, 1...4)
        let seed = try ImageRequest.integer(r, "seed", default: Int(randomSeed()), 0...Int(UInt32.max))
        guard let out = r["out_dir"]?.string, out.hasPrefix("/") else { throw invalid("out_dir must be an absolute supervisor job directory.") }
        let dir = ImageRequest.resolved(URL(fileURLWithPath: out)), jobs = ImageRequest.resolved(support.appendingPathComponent("jobs"))
        guard dir.path.hasPrefix(jobs.path + "/") else { throw invalid("Image output must be inside an Arsenal job directory.") }
        return ZImageRequest(prompt: prompt, width: width, height: height, steps: steps, n: n, seed: UInt32(seed), outDir: dir)
    }
}

extension Runner {
    func loadZImage(_ root: URL, request r: JSONObject, variant: ZImageVariant, dtype: String, cancelled: @escaping () -> Bool) throws -> any ZImageEngine {
        guard dtype == "bf16" else {
            throw WorkerFailure(code: "unsupported_dtype", message: "\(variant.title) runs in its release precision, BF16.")
        }
        let assets = try ZImageServing.assets(r)
        do {
            return try zImageLoader(variant, root, assets.textEncoder, assets.vae, cancelled)
        } catch is CancellationError {
            throw KleinRequestCancelled()
        } catch let error as ZImageError where error.missingWeights {
            throw WorkerFailure(code: "missing_weights", message: error.message)
        }
    }

    func generateZImage(_ r: JSONObject, engine: any ZImageEngine) throws {
        let id = r["id"] ?? .null, number = id.number ?? -1
        let request = try ZImageRequest.parse(r, variant: engine.variant, support: supportDirectory)
        try FileManager.default.createDirectory(at: request.outDir, withIntermediateDirectories: true)
        var files: [JSONValue] = [], seeds: [JSONValue] = [], written: [URL] = []
        let start = Date(), total = request.steps * request.n
        do {
            for i in 0..<request.n {
                if jobs.cancelled(number) { throw KleinRequestCancelled() }
                let seed = UInt32(truncatingIfNeeded: UInt64(request.seed) + UInt64(i))
                let out = try engine.image(prompt: request.prompt, width: request.width, height: request.height, steps: request.steps, seed: UInt64(seed)) { step, steps in
                    let done = i * steps + step
                    try? self.wire.send([
                        "id": id, "event": "progress", "phase": "step", "step": .number(Double(done)), "total": .number(Double(total)),
                        "fraction": .number(Double(done) / Double(total))
                    ])
                    if self.jobs.cancelled(number) { throw KleinRequestCancelled() }
                }
                if jobs.cancelled(number) { throw KleinRequestCancelled() }
                let file = request.outDir.appendingPathComponent("image-\(i + 1)-\(String(format: "%08x", seed)).png")
                try PNG.write(out.pixels, width: out.width, height: out.height, to: file)
                written.append(file)
                let data = try Data(contentsOf: file)
                files.append([
                    "id": .string("image-\(i + 1)"), "path": .string(file.path), "mime": "image/png", "width": .number(Double(out.width)),
                    "height": .number(Double(out.height)), "bytes": .number(Double(data.count)),
                    "sha256": .string(SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined())
                ])
                seeds.append(.number(Double(seed)))
            }
        } catch {
            for file in written { try? FileManager.default.removeItem(at: file) }
            throw error
        }
        try wire.reply(id, ["files": .array(files), "seed": .number(Double(request.seed)), "seeds": .array(seeds), "seconds": .number(Date().timeIntervalSince(start))])
    }
}
