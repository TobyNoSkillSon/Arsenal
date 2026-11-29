// SPDX-License-Identifier: MIT
import Foundation
import Testing
import ArsenalCore
@testable import ArsenalCommands

/// Review fix (11 Nov): `catalog pin` sent every `[[asset]]` to Hugging Face, so ReLift's GitHub-release asset
/// (`repo_type = "url"`) made `pin --all` throw and stop. A url asset now passes through unchanged; Hugging Face assets
/// are still pinned.
struct CatalogPinURLAssetTests {
    private var repo: URL { URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent() }

    @Test func urlAssetsPassThroughAndHuggingFaceAssetsArePinned() async throws {
        var parser = TOMLParser(try String(contentsOf: repo.appendingPathComponent("models/relift/model.toml"), encoding: .utf8))
        let doc = try parser.parse()
        guard case .array(let assets) = doc["asset"] else { Issue.record("ReLift declares no assets"); return }
        let url = try #require(
            assets.first {
                if case .table(let t) = $0 { return t["repo_type"] == .string("url") }; return false
            })
        let refused: (WeightSpec) async throws -> [DerivedFile] = { _ in throw ManifestError.invalid("a url asset was sent to Hugging Face") }
        #expect(try await CatalogCommand.pinned(url, dtype: "asset", pins: refused) == url)

        let hub: TOMLValue = .table([
            "id": .string("other"), "repo": .string("owner/model"), "revision": .string(String(repeating: "a", count: 40)), "files": .array([.string("a.bin")]),
            "licence": .string("MIT")
        ])
        let pin = DerivedFile(path: "a.bin", bytes: 7, sha256: String(repeating: "b", count: 64))
        let pinned = try await CatalogCommand.pinned(hub, dtype: "asset") { source in
            #expect(source.repo == "owner/model")
            return [pin]
        }
        guard case .table(let table) = pinned else { Issue.record("pinned asset is not a table"); return }
        #expect(table["sha256"] == .table(["a.bin": .string(pin.sha256)]) && table["bytes"] == .table(["a.bin": .integer(7)]) && table["dtype"] == nil)
    }
}
