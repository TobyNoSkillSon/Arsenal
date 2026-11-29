// SPDX-License-Identifier: MIT
import ArsenalWire
import Foundation
import IntegrationKit
import MLX
import Testing
@testable import GeometryWorker

/// One end-to-end smoke of the default path with the trained weights: Get's `cast:geometry-solv3r-v1` on the released
/// FP32 checkpoint, Load, then `reconstruct` (adaptive) on the views in SOLV3R_E2E_IMAGES (e.g. the maker's `desk`
/// example). Heavy: SOLV3R_WEIGHTS is the jgkwak/solv3r snapshot; SOLV3R_E2E_OUT keeps the outputs when set.
@Suite(.serialized)
struct Solv3REndToEndTests {
    static let env = ProcessInfo.processInfo.environment

    @Test(.heavy, .enabled(if: env["SOLV3R_WEIGHTS"] != nil && env["SOLV3R_E2E_IMAGES"] != nil))
    func castLoadAndReconstructTheDeskViews() throws {
        NativeRuntime.prepare()
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("solv3r-e2e-" + UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let half = root.appendingPathComponent("fp16")
        let receipt = try Solv3RAdapter.conversion.run(
            ["src_dir": .string(Self.env["SOLV3R_WEIGHTS"]!), "dst_dir": .string(half.path), "dtype": "fp16", "group_size": 64, "recipe": "cast:geometry-solv3r-v1"],
            cancellation: NativeCancellation())
        #expect(receipt["files"]?.array?.isEmpty == false)
        let stored = try MLX.loadArrays(url: half.appendingPathComponent("solv3r.safetensors"))
        #expect(stored.count == 363 && stored.values.allSatisfy { $0.dtype == .float16 })

        let adapter = Solv3RAdapter()
        try adapter.load(NativeLoadContext(["model_dir": .string(root.path), "weights_dir": .string(half.path), "dtype": "fp16"]), cancellation: NativeCancellation())
        let out = Self.env["SOLV3R_E2E_OUT"].map { URL(fileURLWithPath: $0) } ?? root.appendingPathComponent("out")
        try fm.createDirectory(at: out, withIntermediateDirectories: true)
        let images = try fm.contentsOfDirectory(atPath: Self.env["SOLV3R_E2E_IMAGES"]!).filter { $0.hasSuffix(".jpg") }.sorted()
        let views: [JSONValue] = images.map { ["path": .string(Self.env["SOLV3R_E2E_IMAGES"]! + "/" + $0)] }
        let result = try adapter.run("reconstruct", input: ["images": .array(views), "out_dir": .string(out.path)], cancellation: NativeCancellation(), emit: { _ in })
        let calls = result["calls"]?.number ?? 0, points = result["points"]?.number ?? 0
        let invalid = result["invalid_pixels"]?.number ?? -1, stride = result["depth_stride"]?.number ?? 0
        print(
            "E2E views \(views.count) calls \(calls) converged \(result["converged"]?.bool ?? false) points \(points) invalid \(invalid) "
                + "depth stride \(stride) last change \(result["last_change"]?.number ?? -1) peak \(Memory.peakMemory / 1_048_576) MiB")
        #expect(result["converged"]?.bool == true && (4...64).contains(Int(calls)))
        // the FP16 state stays finite: every pixel of every view is usable
        #expect(invalid == 0)
        let cameras = result["views"]?.array?.compactMap(\.object) ?? []
        #expect(cameras.count == views.count)
        // view 0 is the world frame: its camera is (close to) the identity
        let first = cameras.first?["c2w"]?.array?.compactMap { $0.array?.compactMap(\.number) } ?? []
        for row in 0..<3 { for col in 0..<3 { #expect(abs(first[row][col] - (row == col ? 1 : 0)) < 0.02) } }
        for camera in cameras {
            let c2w = camera["c2w"]?.array?.compactMap { $0.array?.compactMap(\.number) } ?? []
            print("E2E \(camera["name"]?.string ?? "") t \(c2w.prefix(3).map { String(format: "%.3f", $0[3]) })")
        }
        #expect(points > 100_000)
    }
}
