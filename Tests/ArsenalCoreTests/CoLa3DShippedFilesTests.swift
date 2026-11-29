// SPDX-License-Identifier: MIT
import Foundation
import Testing
import ArsenalCore

/// CoLa3D failed once in the installed app: its runner read `pipeline.json` from its model folder, which only a repository
/// checkout has (the catalog ships the folder's recipe files, CatalogShipping.files). The runner now reads nothing from
/// the folder: TRELLIS.2's pipeline.json arrives as a pinned asset that Get copies into the weights.
struct CoLa3DShippedFilesTests {
    private var repo: URL { URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent() }
    /// The model-folder files CoLa3DAdapter's Load reads (`CoLa3DAdapter.folderFiles` in the Geometry worker, which its own
    /// test pins to this same empty list).
    static let runnerFolderFiles: [String] = []

    @Test func runnerReadsOnlyShippedFolderFilesAndGetsThePipelineThroughGet() throws {
        let folder = repo.appendingPathComponent("models/cola3d")
        let model = try ModelManifest.load(folder)
        let shipped = Set(try CatalogShipping.files(in: folder, model: model))
        #expect(Set(Self.runnerFolderFiles).isSubset(of: shipped), "the runner needs folder files the catalog does not ship")
        // Every folder file a checkout has but the app does not is evidence, never runtime data a dev run could lean on.
        let unshipped = Set(try SafePath.files(in: folder)).subtracting(shipped)
        #expect(!unshipped.contains("pipeline.json") && !FileManager.default.fileExists(atPath: folder.appendingPathComponent("pipeline.json").path))
        #expect(unshipped.allSatisfy { !$0.hasSuffix(".json") || $0.hasPrefix("gate/") || $0.hasPrefix("results/") }, "\(unshipped.sorted())")
        // pipeline.json: a pinned asset converted into the weights, byte-identical to trellis2-4b's own pin.
        let asset = try #require(model.incorporatedAssets.first { $0.id == "cola3d-trellis2-pipeline" })
        #expect(asset.into == "components/cola3d-trellis2-pipeline" && asset.files == ["pipeline.json"])
        let trellis = try ModelManifest.load(repo.appendingPathComponent("models/trellis2-4b"))
        let pinned = try #require(PinnedFilesCheck.baseSources(trellis).first { $0.repo == "microsoft/TRELLIS.2-4B" })
        let ours = try #require(PinnedFilesCheck.baseSources(model).first { $0.repo == "microsoft/TRELLIS.2-4B" })
        #expect(ours.revision == pinned.revision && ours.sha256?["pipeline.json"] == pinned.sha256?["pipeline.json"])
        #expect(ours.bytes?["pipeline.json"] == pinned.bytes?["pipeline.json"])
    }
}
