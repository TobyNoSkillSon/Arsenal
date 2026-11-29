// SPDX-License-Identifier: MIT
import Foundation
import Testing
import ArsenalCore
@testable import ArsenalAPI

/// An embedding and OCR model that records the file paths it was given and whether they existed while it ran.
private actor MediaService: ModelsService {
    var seen: [String: Bool] = [:]
    func rows() -> [ModelRow] {
        [ModelRow(id: "media-fixture", name: "Media fixture", kind: "embeddings", precisions: ["fp16"], states: ["fp16": .init(state: .loaded)], selectedPrecision: "fp16")]
    }
    func operations(id: String) -> [ModelOperation] {
        ["embed", "read_document"].map { ModelOperation(name: $0, title: $0, inputSchema: ["type": "object"], output: "json", stream: false) }
    }
    func answer(op: String, params: JSONObject) -> JSONObject {
        func paths(_ value: JSONValue) -> [String] {
            if let object = value.object { return (object["path"]?.string.map { [$0] } ?? []) + object.values.flatMap(paths) }
            return value.array?.flatMap(paths) ?? []
        }
        for path in paths(.object(params)) { seen[path] = FileManager.default.fileExists(atPath: path) }
        if op == "read_document" { return ["pages": [["index": 0, "markdown": "text"]]] }
        return ["embeddings": .array((params["input"]?.array ?? []).map { _ in [0.25, 0.5] })]
    }
    func run(id: String, op: String, params: JSONObject, sink: RunSink?) async throws -> JSONObject { answer(op: op, params: params) }
    func get(id: String, precision: String) async throws {}
    func load(id: String, precision: String?, fast: Bool?) async throws {}
    func unload(id: String) async throws {}
    func setPrecision(id: String, precision: String) async throws {}
    func setKeepHot(id: String, on: Bool) async throws {}
    func delete(id: String) async throws {}
    func runRaw(id: String, op: String, params: JSONObject) async throws -> Data { Data() }
    func menuActions() async -> [LoadedAction] { [] }
    func memory() async -> MemorySnapshot { .init() }
    func updateMemory(_ settings: MemorySettings) async throws {}
    func updateSettings(_ settings: ResidencySettings) async throws {}
    func settings() async -> ResidencySettings { .init() }
    func kinds() async -> [KindSpec] { KindSpec.defaults }
    func cancelGet(id: String) async {}
    func catalogStatus() async -> CatalogStatus { .init(source: "fixture", verified: true) }
    func events() async -> AsyncStream<ServiceEvent> { AsyncStream { $0.finish() } }
}

/// Inline image, audio and PDF inputs sent over HTTP are written for the model to read and removed when the request
/// ends, so an indexing loop does not fill the disk until the next app start.
@Test func inlineMediaFilesAreRemovedWhenTheRequestEnds() async throws {
    let support = URL(fileURLWithPath: "/private/tmp/arsenal-inline-media-" + UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: support) }
    let service = MediaService()
    let server = ArsenalAPIServer(service: service, supportDirectory: support, port: 0)
    let port = try await server.start(); defer { server.stop() }
    let png = "data:image/png;base64," + Data([0x89, 0x50, 0x4E, 0x47]).base64EncodedString()
    let wav = Data("RIFF".utf8).base64EncodedString()
    let pdf = "data:application/pdf;base64," + Data("%PDF-1.4".utf8).base64EncodedString()
    let calls: [(String, JSONObject)] = [
        ("/v1/embeddings", ["input": [["type": "image_url", "image_url": ["url": .string(png)]], ["type": "input_audio", "input_audio": ["format": "wav", "data": .string(wav)]]]]),
        ("/v2/embed", ["images": [.string(png)]]),
        ("/providers/mistral/v1/ocr", ["document": ["type": "document_url", "document_url": .string(pdf)]])
    ]
    for (path, body) in calls {
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)" + path)!)
        request.httpMethod = "POST"; request.timeoutInterval = 10; request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try WireJSON.encode(body)
        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 200, "\(path): \(String(decoding: data, as: UTF8.self))")
    }
    let seen = await service.seen
    #expect(seen.count == 4)
    #expect(seen.values.allSatisfy { $0 }, "every file existed while the model ran")
    for path in seen.keys { #expect(!FileManager.default.fileExists(atPath: path), "left behind: \(path)") }
    let inbox = support.appendingPathComponent("inbox")
    #expect(((try? FileManager.default.contentsOfDirectory(atPath: inbox.path)) ?? []).isEmpty)
}
