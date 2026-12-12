// SPDX-License-Identifier: MIT
import Foundation
import Testing
@testable import ArsenalCore

/// MoGe-3's weights were relicensed by Microsoft on 11 Dec 2026 from MIT to CC BY-NC-SA 4.0 (non-commercial). The
/// folder, the generated model list and the shipped catalog must all say so, so the app shows it as non-commercial.
struct MoGe3LicenceTests {
    private var repo: URL { URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent() }

    @Test func folderDeclaresNonCommercialWeights() throws {
        let text = try String(contentsOf: repo.appendingPathComponent("models/moge-3-vitl/model.toml"), encoding: .utf8)
        let manifest = try TOMLParser.decode(ModelManifest.self, from: text)
        #expect(manifest.licence.spdx == "CC-BY-NC-SA-4.0" && manifest.licence.commercial == false)
        #expect(manifest.licence.url.hasPrefix("https://huggingface.co/microsoft/moge-3-vitl/"))
        #expect(manifest.licence.conditions?.contains("Non-commercial") == true)
    }

    @Test func modelListAndCatalogMatchTheFolder() throws {
        let docs = try String(contentsOf: repo.appendingPathComponent("docs/MODELS.md"), encoding: .utf8)
        let row = try #require(docs.split(separator: "\n").first { $0.hasPrefix("| [MoGe-3 ViT-L]") })
        #expect(row.contains("NonCommercial-ShareAlike") && !row.contains("| [MIT]"))
        #expect(IntegrationReferences.models.contains(String(row)))
        let catalog = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: repo.appendingPathComponent("Resources/catalog/catalog.json"))) as? [String: Any])
        let models = try #require(catalog["models"] as? [[String: Any]])
        let moge = try #require(models.first { ($0["manifest"] as? [String: Any])?["id"] as? String == "moge-3-vitl" })
        let licence = try #require((moge["manifest"] as? [String: Any])?["licence"] as? [String: Any])
        #expect(licence["spdx"] as? String == "CC-BY-NC-SA-4.0" && licence["commercial"] as? Bool == false)
    }
}
