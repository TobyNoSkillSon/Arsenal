// SPDX-License-Identifier: MIT
import Foundation
import Testing
import ArsenalCore

/// The four auxiliary repositories that ship FP32 weights are `[[asset]] into` components: Get converts each once
/// into the model's FP16 base snapshot and keeps no separate FP32 snapshot on disk.
struct IncorporatedAssetFoldersTests {
    private var repo: URL { (0..<3).reduce(URL(fileURLWithPath: #filePath)) { url, _ in url.deletingLastPathComponent() } }

    @Test func fp32AuxiliaryAssetsFoldIntoTheHalfBase() throws {
        let expected: [String: [String: String]] = [
            "sam-audio-small": ["sam-t5-base": "text_encoder"], "sam-audio-base": ["sam-t5-base": "text_encoder"],
            "sam-audio-large": ["sam-t5-base": "text_encoder"], "yue2-3b": ["yue2-vae": "vae"],
            "trellis2-4b": ["trellis-structure-decoder": "components/trellis-structure-decoder", "trellis-dinov3": "components/trellis-dinov3"],
            "idol": ["idol-dinov3": "components/idol-dinov3", "idol-flux2-vae": "components/idol-flux2-vae"],
            "cola3d": [
                "cola3d-dinov3": "components/cola3d-dinov3", "cola3d-structure-decoder": "components/cola3d-structure-decoder",
                "cola3d-utonia": "components/cola3d-utonia", "cola3d-trellis2-pipeline": "components/cola3d-trellis2-pipeline"
            ]
        ]
        for (id, assets) in expected {
            let folder = FileManager.default.fileExists(atPath: repo.appendingPathComponent("models/" + id).path) ? "models/" : "retired-models/"
            let model = try ModelManifest.load(repo.appendingPathComponent(folder + id))
            #expect(Dictionary(uniqueKeysWithValues: model.incorporatedAssets.map { ($0.id, $0.into ?? "") }) == assets, "\(id)")
            #expect(model.separateAssets.isEmpty, "\(id) keeps no separate asset snapshot")
            #expect(model.conversionRecipe(for: model.basePrecision)?.hasPrefix("cast:") == true)
        }
    }

    /// HairDeck folds DINOv3 and SAM 3.1 into its base; the CLIP BPE files stay the shared `clip-bpe` asset, identical to
    /// SAM 3.1's own declaration.
    @Test func hairDeckIncorporatesItsEncodersAndSharesTheTokenizer() throws {
        let model = try ModelManifest.load(repo.appendingPathComponent("models/hairdeck"))
        #expect(
            Dictionary(uniqueKeysWithValues: model.incorporatedAssets.map { ($0.id, $0.into ?? "") })
                == ["hairdeck-dinov3": "components/hairdeck-dinov3", "hairdeck-sam31": "components/hairdeck-sam31"])
        #expect(model.separateAssets.map(\.id) == ["clip-bpe"])
        #expect(model.conversionRecipe(for: model.basePrecision) == "cast:geometry-hairdeck-v1")
        let sam = try ModelManifest.load(repo.appendingPathComponent("models/sam3.1"))
        let shared = try #require(sam.selectedAssets.first { $0.id == "clip-bpe" })
        let own = try #require(model.selectedAssets.first { $0.id == "clip-bpe" })
        #expect(own == shared)
    }
}
