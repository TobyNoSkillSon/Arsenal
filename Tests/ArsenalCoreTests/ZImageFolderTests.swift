// SPDX-License-Identifier: MIT
import Foundation
import Testing
@testable import ArsenalCore

/// Z-Image Turbo and NitroFusion 2 (models/z-image-turbo, models/nitrofusion2; 8 Nov 2026): two signed images folders
/// served by the bundled flux worker. Each snapshot holds only its transformer; the Qwen3-4B text encoder and the VAE
/// are shared assets declared identically in both, so Get keeps one copy of them for the pair.
struct ZImageFolderTests {
    private var repo: URL { URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent() }
    private func load(_ id: String) throws -> ModelManifest {
        try ModelManifest.load(repo.appendingPathComponent("models/" + id), kindsDirectory: repo.appendingPathComponent("Resources/kinds"))
    }

    @Test(arguments: ["z-image-turbo", "nitrofusion2"])
    func folderValidatesAsAFluxWorkerImagesModel(_ id: String) throws {
        let model = try load(id)
        #expect(model.id == id && model.kind == "images" && model.architecture == id && model.schema == 3)
        #expect(model.runners.count == 1 && model.runners[0].worker == "flux" && model.runners[0].entry == nil && model.runners[0].language == "swift")
        #expect(model.weights.dtype == "bf16" && model.precisions == ["bf16"] && model.derive == nil)
        #expect(model.operations.map(\.name) == ["generate"])
        #expect(model.licence.spdx == "Apache-2.0" && model.licence.commercial)
        // The maker's licence at a pinned revision: NitroFusion 2's own repo; for Turbo, Tongyi's card (the BF16 copy's
        // repo has no licence file), the revision its VAE asset pins.
        let pins = [model.weights.repo + "/blob/" + model.weights.revision] + model.separateAssets.map { $0.repo + "/blob/" + $0.revision }
        #expect(pins.contains { model.licence.url.contains($0) }, "\(model.licence.url)")
        #expect(model.problems(folder: repo.appendingPathComponent("models/" + id), kindsDirectory: repo.appendingPathComponent("Resources/kinds")).isEmpty)
        // Only the transformer shards (and NitroFusion 2's LoRA and licence): no text encoder or VAE in the snapshot.
        #expect(model.weights.files.filter { $0.hasPrefix("transformer/") }.count == 3)
        #expect(!model.weights.files.contains { $0.hasPrefix("text_encoder/") || $0.hasPrefix("vae/") || $0.hasPrefix("tokenizer/") })
        #expect(model.separateAssets.map(\.id) == ["qwen3-4b-text-encoder", "z-image-vae"])
        for asset in model.separateAssets {
            #expect(asset.sha256?.count == asset.files.count && asset.bytes?.count == asset.files.count && asset.into == nil)
        }
    }

    @Test func bothModelsShareOneTextEncoderAndVAE() throws {
        let turbo = try load("z-image-turbo"), nitro = try load("nitrofusion2")
        #expect(turbo.separateAssets == nitro.separateAssets)
        let text = try #require(turbo.separateAssets.first { $0.id == "qwen3-4b-text-encoder" })
        // FLUX.2 Klein 4B's own text-encoder and tokenizer files (same SHA-256), so Get reuses its blobs.
        let klein = try load("flux2-klein-4b")
        #expect(text.repo == klein.weights.repo && text.revision == klein.weights.revision)
        for file in text.files { #expect(text.sha256?[file] == klein.weights.sha256?[file] && text.bytes?[file] == klein.weights.bytes?[file], "\(file)") }
        #expect(turbo.weights.bytes?.values.reduce(0, +) == 12_309_873_792)
        #expect(nitro.weights.bytes?.values.reduce(0, +) == 12_691_438_526)
        #expect(nitro.weights.files.contains("nf2-dedistill-lora.safetensors"))
    }

    /// Review, 8 Nov: without a declared figure Load admission treated the need as unknown (fits) and Get more models
    /// showed the transformer's 12 GB. The 2048 x 2048 quick-check peak is declared, so a 16 or 24 GB Mac is asked first.
    @Test(arguments: ["z-image-turbo", "nitrofusion2"])
    func loadAdmissionUsesTheDeclaredPeak(_ id: String) throws {
        let model = try load(id)
        #expect(model.formats.map(\.id) == ["bf16"] && model.formats[0].ramMB == 44000 && model.formats[0].runners == ["native"])
        var row = ModelRow(id: id, name: model.name, kind: model.kind, precisions: model.precisions)
        row.formats = model.formats
        for freeMB in [16000.0, 24000] {
            let small = LoadMemoryAssessment(row: row, precision: "bf16", forecast: nil, freeMB: freeMB)
            #expect(small.neededGB == 44 && !small.fits && small.basis == .forecast, "\(freeMB)")
        }
        #expect(LoadMemoryAssessment(row: row, precision: "bf16", forecast: nil, freeMB: 64000).fits)
        let shown = CatalogEntry.ramMB(row: row, precision: "bf16", forecast: nil, measuredMB: nil, declaredMB: nil, sizeBytes: 12_309_873_792)
        #expect(shown == 44000)
    }

    @Test func stepsFollowEachModelsDistillation() throws {
        let turbo = try load("z-image-turbo"), nitro = try load("nitrofusion2")
        #expect(turbo.settings.first { $0.id == "steps" }?.defaultValue == .number(8))
        #expect(nitro.settings.first { $0.id == "steps" }?.defaultValue == .number(2))
        for model in [turbo, nitro] {
            #expect(model.settings.first { $0.id == "seed" }?.defaultValue == nil)
            #expect(!model.settings.contains { $0.id == "guidance" })
        }
        let schema = try WireJSON.decode(Data(contentsOf: repo.appendingPathComponent("models/nitrofusion2/ops/generate.input.json")))
        #expect(schema["properties"]?["steps"]?["maximum"] == 4 && schema["additionalProperties"] == false)
        #expect(schema["properties"]?["guidance"] == nil && schema["properties"]?["negative_prompt"] == nil)
    }
}
