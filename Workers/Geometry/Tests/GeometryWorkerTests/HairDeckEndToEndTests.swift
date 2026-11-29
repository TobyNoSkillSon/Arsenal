// SPDX-License-Identifier: MIT
import ArsenalWire
import Foundation
import IntegrationKit
import MLX
import Testing
@testable import GeometryWorker
@testable import MLXHairDeck

/// One end-to-end smoke of the default path with the trained weights: Get's base cast of the pinned hyz317/HairDeck
/// files (HAIRDECK_SOURCE, a plain copy of them), the converted DINOv3 and SAM 3.1 components (HAIRDECK_DINO_COMPONENT,
/// HAIRDECK_SAM_COMPONENT: directories as Get stores them) and the CLIP BPE asset (HAIRDECK_CLIP_BPE), Load, then
/// `image_to_hair` with the defaults on HAIRDECK_E2E_IMAGE (an RGBA character, as BiRefNet's pre-step hands it over).
/// HAIRDECK_E2E_OUT keeps the outputs when set.
@Suite(.serialized)
struct HairDeckEndToEndTests {
    static let env = ProcessInfo.processInfo.environment
    static var enabled: Bool {
        ["HAIRDECK_SOURCE", "HAIRDECK_DINO_COMPONENT", "HAIRDECK_SAM_COMPONENT", "HAIRDECK_CLIP_BPE", "HAIRDECK_E2E_IMAGE"].allSatisfy { env[$0] != nil }
    }

    @Test(.heavy, .enabled(if: enabled))
    func castLoadAndMakeHair() throws {
        NativeRuntime.prepare()
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("hairdeck-e2e-" + UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let half = root.appendingPathComponent("fp16")
        let context = NativeConversionContext(
            source: URL(fileURLWithPath: Self.env["HAIRDECK_SOURCE"]!), assets: [:], destination: half, precision: "fp16", half: .float16)
        try context.convertTree(from: context.source, cancellation: NativeCancellation(), eligible: { _, _ in false })
        let stored = try MLX.loadArrays(url: half.appendingPathComponent(HairDeckWeights.imageModel))
        #expect(stored.count == 236 && stored.values.allSatisfy { $0.dtype == .float16 })
        try fm.createDirectory(at: half.appendingPathComponent("components"), withIntermediateDirectories: true)
        try fm.createSymbolicLink(
            at: half.appendingPathComponent(HairDeckWeights.dinoComponent), withDestinationURL: URL(fileURLWithPath: Self.env["HAIRDECK_DINO_COMPONENT"]!))
        try fm.createSymbolicLink(
            at: half.appendingPathComponent(HairDeckWeights.samComponent), withDestinationURL: URL(fileURLWithPath: Self.env["HAIRDECK_SAM_COMPONENT"]!))

        let adapter = HairDeckAdapter()
        try adapter.load(
            NativeLoadContext([
                "model_dir": .string(root.path), "weights_dir": .string(half.path), "dtype": "fp16",
                "assets": ["clip-bpe": .string(Self.env["HAIRDECK_CLIP_BPE"]!)]
            ]), cancellation: NativeCancellation())
        let out = Self.env["HAIRDECK_E2E_OUT"].map { URL(fileURLWithPath: $0) } ?? root.appendingPathComponent("out")
        try fm.createDirectory(at: out, withIntermediateDirectories: true)
        let start = Date()
        // HAIRDECK_E2E_VARIATIONS (1 to 4, default 1): more seeds in the one request, for the spread of card and chain counts
        let count = Int(Self.env["HAIRDECK_E2E_VARIATIONS"] ?? "1") ?? 1
        var input: JSONObject = ["image": ["path": .string(Self.env["HAIRDECK_E2E_IMAGE"]!)], "out_dir": .string(out.path)]
        if count > 1 { input["variations"] = .number(Double(count)) }
        let result = try adapter.run("image_to_hair", input: input, cancellation: NativeCancellation(), emit: { _ in })
        for v in result["variations"]?.array?.compactMap(\.object) ?? [] {
            print("E2E seed \(v["seed"]?.number ?? -1) cards \(v["cards"]?.number ?? 0) chains \(v["chains"]?.number ?? 0)")
        }
        let variation = result["variations"]?.array?.first?.object ?? [:]
        let cards = variation["cards"]?.number ?? 0, chains = variation["chains"]?.number ?? 0
        print(
            "E2E cards \(cards) chains \(chains) colors \(variation["colors"]?.bool ?? false) box \(result["box"]?.array?.compactMap(\.number) ?? []) "
                + "notes \(result["notes"]?.array?.compactMap(\.string) ?? []) seconds \(Int(Date().timeIntervalSince(start))) peak \(Memory.peakMemory / 1_048_576) MiB")
        #expect((20...192).contains(Int(cards)))
        #expect(chains >= 1 && variation["colors"]?.bool == true)
        let ids = result["files"]?.array?.compactMap { $0.object?["id"]?.string } ?? []
        #expect(Array(ids.prefix(5)) == ["model_input", "cards-0", "hair-0", "hair-chains-0", "chains-0"] && ids.count == 1 + 4 * count)
    }
}
