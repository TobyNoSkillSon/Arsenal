// SPDX-License-Identifier: MIT
import Foundation
import Testing
@testable import ArsenalCore
@testable import ArsenalAPI

/// r-t9zwyx: an agent read `local:false` and zero `downloadBytes` on a downloaded catalog model as "not on this Mac".
/// `local` means an unsigned local folder; `installed` is the field that says whether a precision is on this Mac.
@Suite struct ModelsInstalledFieldTests {
    @Test func controlModelsSaysWhichRowsAreOnThisMac() async throws {
        let support = FileManager.default.temporaryDirectory.appendingPathComponent("arsenal-installed-field-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: support) }
        var signedReady = ModelRow(id: "signed-ready", name: "Signed", kind: "voices", precisions: ["bf16", "int8"], downloadBytes: ["bf16": 0, "int8": 0])
        signedReady.states = ["bf16": .init(state: .ready), "int8": .init(state: .notInstalled)]
        var folderReady = ModelRow(id: "folder-ready", name: "Folder", kind: "voices", precisions: ["fp16"])
        folderReady.local = true; folderReady.states = ["fp16": .init(state: .ready)]
        let downloading = ModelRow(id: "downloading", name: "Fetching", kind: "voices", states: ["bf16": .init(state: .downloading, progress: 0.2)])
        let updating = ModelRow(id: "updating", name: "Update waiting", kind: "voices", states: ["bf16": .init(state: .updateAvailable, phase: "updateAvailable")])
        let loaded = ModelRow(id: "loaded", name: "Loaded", kind: "voices", states: ["bf16": .init(state: .loaded)])
        let service = StubModelsService(rows: [signedReady, folderReady, downloading, updating, loaded], supportDirectory: support)
        let server = ArsenalAPIServer(service: service, supportDirectory: support, port: 0)
        let port = try await server.start(); defer { server.stop() }
        let (data, response) = try await URLSession.shared.data(from: URL(string: "http://127.0.0.1:\(port)/arsenal/v1/models")!)
        #expect((response as? HTTPURLResponse)?.statusCode == 200)
        let rows = try #require(try JSONSerialization.jsonObject(with: data) as? [[String: Any]])
        let byID = Dictionary(uniqueKeysWithValues: rows.compactMap { row in (row["id"] as? String).map { ($0, row) } })
        #expect(byID.count == 5)
        #expect(byID["signed-ready"]?["installed"] as? Bool == true)
        #expect(byID["signed-ready"]?["local"] as? Bool == false)
        #expect(byID["folder-ready"]?["installed"] as? Bool == true)
        #expect(byID["folder-ready"]?["local"] as? Bool == true)
        #expect(byID["downloading"]?["installed"] as? Bool == false)
        #expect(byID["updating"]?["installed"] as? Bool == true)
        #expect(byID["loaded"]?["installed"] as? Bool == true)
    }
}
