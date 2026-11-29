// SPDX-License-Identifier: MIT
import CoreGraphics
import Foundation
import ImageIO
import IntegrationKit
import MLX
import ArsenalWire
import Testing
import UniformTypeIdentifiers
@testable import GeometryWorker
@testable import MLXSolv3R

/// Solv3R without inference: checkpoint mapping against the graph's shapes, preprocessing weights against PyTorch's,
/// camera conversion, export helpers and request limits.
@Suite struct Solv3RTests {
    static func close(_ a: [Float], _ b: [Float], _ tolerance: Float = 2e-6) -> Bool {
        a.count == b.count && zip(a, b).allSatisfy { abs($0 - $1) <= tolerance }
    }

    static var header: [(String, [Int])] {
        Solv3RHeaderFixture.tensors.split(separator: "\n").map { line -> (String, [Int]) in
            let parts = line.split(separator: " ")
            return (String(parts[0]), parts[1].split(separator: "x").map { Int($0)! })
        }
    }

    /// Without MLX: every checkpoint tensor maps to one distinct name (only DINOv2's mask token is dropped), and exactly
    /// the convolution kernels are permuted.
    @Test func everyCheckpointTensorMapsToADistinctName() {
        let entries = Self.header
        #expect(entries.count == Solv3RWeights.checkpointTensorCount)
        let names = entries.compactMap { Solv3RWeights.mappedName($0.0) }
        #expect(names.count == 362 && Set(names).count == 362)
        let permuted = entries.filter { key, shape in Solv3RWeights.mappedName(key).flatMap { Solv3RWeights.permutation($0, shape: shape) } != nil }
        #expect(permuted.count == entries.filter { $0.1.count == 4 && $0.0.hasSuffix(".weight") }.count)
        #expect(permuted.filter { $0.0.hasSuffix(".0.0.weight") && $0.0.contains("upsample_blocks") }.count == 3)
    }

    /// The graph's parameter shapes (building modules needs the Metal library, hence heavy; nothing is evaluated).
    @Test(.heavy, .enabled(if: ProcessInfo.processInfo.environment["ARSENAL_MLX_METALLIB"] != nil))
    func everyCheckpointTensorMapsOntoTheGraphWithItsShape() throws {
        NativeRuntime.prepare()
        let entries = Self.header
        let graph = Dictionary(uniqueKeysWithValues: Solv3RNetwork(.released).parameters().flattened().map { ($0.0, $0.1.shape) })
        var mapped = Set<String>()
        for (key, shape) in entries {
            guard let name = Solv3RWeights.mappedName(key) else {
                #expect(key == "base.patch_embed_encoder.mask_token")
                continue
            }
            let permuted = Solv3RWeights.permutation(name, shape: shape).map { axes in axes.map { shape[$0] } } ?? shape
            #expect(graph[name] == permuted, "\(key) -> \(name): \(permuted) vs \(graph[name] ?? [])")
            #expect(mapped.insert(name).inserted, "\(name) mapped twice")
        }
        #expect(mapped == Set(graph.keys), "unmapped graph parameters: \(Set(graph.keys).subtracting(mapped).sorted().prefix(5))")
        #expect(graph.count == 362)
    }

    @Test func checkpointNamesFollowUpstreamRemapping() {
        #expect(Solv3RWeights.mappedName("base.depth_decoder.upsample_blocks.1.0.0.weight") == "depth_head.upsample.1.up.weight")
        #expect(Solv3RWeights.mappedName("base.depth_decoder.upsample_blocks.2.0.1.bias") == "depth_head.upsample.2.conv.bias")
        #expect(Solv3RWeights.mappedName("base.depth_decoder.upsample_blocks.0.2.layers.3.weight") == "depth_head.upsample.0.res.1.norm2.weight")
        #expect(Solv3RWeights.mappedName("base.depth_decoder.output_block.2.weight") == "depth_head.out_conv2.weight")
        #expect(Solv3RWeights.mappedName("base.ray_decoder.blocks.1.attn.q_norm.weight") == "ray_head.trunk.blocks.1.attn.q_norm.weight")
        #expect(Solv3RWeights.mappedName("base.ray_decoder.head.weight") == "ray_head.head.weight")
        #expect(Solv3RWeights.mappedName("base.camera_head.mlp.3.bias") == "camera_head.fc2.bias")
        #expect(Solv3RWeights.mappedName("g_global") == "block.g_global")
        #expect(Solv3RWeights.mappedName("target_rms") == "block.target_rms")
        #expect(Solv3RWeights.mappedName("base.patch_embed_encoder.mask_token") == nil)
        #expect(Solv3RWeights.mappedName("unknown.tensor") == nil)
        #expect(Solv3RWeights.permutation("depth_head.upsample.0.up.weight", shape: [386, 256, 2, 2]) == [1, 2, 3, 0])
        #expect(Solv3RWeights.permutation("encoder.patch_embed.proj.weight", shape: [768, 3, 14, 14]) == [0, 2, 3, 1])
        #expect(Solv3RWeights.permutation("block.inj.weight", shape: [768, 768]) == nil)
    }

    /// Weights captured from torch 2.15 `F.interpolate(eye, align_corners=False)`.
    @Test func resampleWeightsMatchPyTorch() {
        #expect(
            Self.close(
                Solv3RResample.weights(input: 5, output: 3, filter: .bicubic),
                [0.584615, 0.446154, 0, -0.030769, 0, -0.037209, 0.246512, 0.581395, 0.246512, -0.037209, 0, -0.030769, 0, 0.446154, 0.584615]))
        #expect(
            Self.close(
                Solv3RResample.weights(input: 7, output: 3, filter: .bilinear),
                [0.357143, 0.428571, 0.214286, 0, 0, 0, 0, 0, 0.058824, 0.235294, 0.411765, 0.235294, 0.058824, 0, 0, 0, 0, 0, 0.214286, 0.428571, 0.357143]))
        #expect(
            Self.close(
                Solv3RResample.weights(input: 4, output: 6, filter: .bicubic),
                [
                    1.065789, -0.065789, 0, 0, 0.529412, 0.529412, -0.058824, 0, -0.05787, 0.9375, 0.131945, -0.011574,
                    -0.011574, 0.131944, 0.9375, -0.05787, 0, -0.058824, 0.529412, 0.529412, 0, 0, -0.06579, 1.06579
                ]))
        #expect(Self.close(Solv3RResample.bilinearWeights(input: 3, output: 5), [1, 0, 0, 0.6, 0.4, 0, 0, 1, 0, 0, 0.4, 0.6, 0, 0, 1]))
        let w = Solv3RResample.weights(input: 37, output: 36, filter: .bicubic)
        #expect(Self.close(Array(w[(17 * 37 + 14)..<(17 * 37 + 21)]), [0, 0, -0.066595, 0.583227, 0.547276, -0.063908, 0]))
        let v = Solv3RResample.weights(input: 37, output: 27, filter: .bicubic)
        #expect(Self.close(Array(v[(5 * 37 + 3)..<(5 * 37 + 12)]), [0, 0, -0.046861, 0.159534, 0.729263, 0.208948, -0.050885, 0, 0]))
    }

    @Test func modelSizeRoundsSidesToPatchesAsPython() {
        #expect(Solv3RResample.modelSize(height: 378, width: 504) == (378, 504))
        #expect(Solv3RResample.modelSize(height: 3024, width: 4032) == (378, 504))
        #expect(Solv3RResample.modelSize(height: 1080, width: 1920) == (280, 504))
        #expect(Solv3RResample.modelSize(height: 504, width: 504) == (504, 504))
        #expect(Solv3RResample.modelSize(height: 10, width: 4000) == (14, 504))
        // 21 / 14 = 1.5 rounds half to even (2), as Python's round
        #expect(Solv3RResample.modelSize(height: 21, width: 504) == (28, 504))
    }

    @Test func uvGridFollowsMoGe() {
        let uv = Solv3RResample.uvValues(height: 2, width: 3, aspect: 1.5)
        let sx = Float(1.5 / (1 + 2.25).squareRoot()), sy = Float(1 / (1 + 2.25).squareRoot())
        #expect(Self.close(Array(uv[0..<2]), [-sx * 2 / 3, -sy / 2], 1e-6))
        #expect(Self.close(Array(uv[10..<12]), [sx * 2 / 3, sy / 2], 1e-6))
    }

    @Test func poseEncodingGivesCamerasAsUpstream() {
        let identity = Solv3RCamera(poseEncoding: [0.5, -1, 2, 0, 0, 0, 2, 0.8, 1.05], height: 378, width: 504)
        #expect(identity.c2w == [[1, 0, 0, 0.5], [0, 1, 0, -1], [0, 0, 1, 2], [0, 0, 0, 1]])
        #expect(abs(identity.k[0][0] - 252 / tan(0.525)) < 1e-9 && abs(identity.k[1][1] - 189 / tan(0.4)) < 1e-9)
        #expect(identity.k[0][2] == 252 && identity.k[1][2] == 189)
        // 90 degrees about z (xyzw), FoV clamped into (1e-3, pi - 1e-3)
        let s = 0.5.squareRoot()
        let turned = Solv3RCamera(poseEncoding: [0, 0, 0, 0, 0, s, s, 0, 4], height: 10, width: 10)
        let r = turned.c2w
        #expect(abs(r[0][1] + 1) < 1e-12 && abs(r[1][0] - 1) < 1e-12 && abs(r[2][2] - 1) < 1e-12)
        #expect(abs(turned.k[1][1] - 5 / tan(0.0005)) < 1e-6 && abs(turned.k[0][0] - 5 / tan(0.5 * (Double.pi - 1e-3))) < 1e-9)
    }

    @Test func confidentPointsAndPLYFollowExport() {
        // quantile as numpy (linear): of [1, 2, 3, 4] at 0.5 is 2.5
        #expect(Solv3RExport.quantile([4, 1, 3, 2], 0.5) == 2.5)
        let points: [Float] = [0, 0, 1, 0, 0, 2, .nan, 0, 3, 0, 0, 4]
        // the quantile is over usable pixels (confidences 1, 2, 4: median 2), as upstream with a validity mask
        #expect(Solv3RExport.confidentIndices(points: points, confidence: [1, 2, 3, 4], keep: 0.5) == ([1, 3], 3))
        #expect(Solv3RExport.confidentIndices(points: points, confidence: [1, 2, 3, 4], keep: 1) == ([0, 1, 3], 3))
        let ply = Solv3RExport.plyData(xyz: [1, 2, 3, -1, 0.5, 0], rgb: [255, 0, 7, 1, 2, 3])
        let header =
            "ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\n"
            + "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        #expect(ply.prefix(header.utf8.count) == Data(header.utf8))
        #expect(ply.count == header.utf8.count + 30)
        let body = Array(ply.suffix(30))
        #expect(body[0..<4] == [0, 0, 0x80, 0x3f][...] && body[12..<15] == [255, 0, 7][...] && body[27..<30] == [1, 2, 3][...])
        #expect(Solv3RExport.thinned(10, limit: 4) == [0, 2, 5, 7])
        #expect(Solv3RExport.thinned(3, limit: 4) == [0, 1, 2])
    }

    /// A non-finite confidence, a non-positive or non-finite depth, or a non-finite point drops that pixel, not the job.
    @Test func invalidPixelsAreDroppedOneByOne() {
        let points: [Float] = [0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0, 4, 0, 0, 5, 0, .infinity, 6]
        let confidence: [Float] = [1, .infinity, 3, .nan, 5, 6]
        let depth: [Float] = [1, 2, 0, 4, 5, 6]
        // usable: pixel 0 (conf 1) and pixel 4 (conf 5); pixel 2 has zero depth, 5 a non-finite point
        let selection = Solv3RExport.confidentIndices(points: points, confidence: confidence, depth: depth, keep: 0.5)
        #expect(selection.valid == 2 && selection.indices == [4])
        #expect(Solv3RExport.confidentIndices(points: points, confidence: [Float](repeating: .nan, count: 6), depth: depth, keep: 1) == ([], 0))
    }

    /// The point cloud keeps its share of the 60 MiB budget; depth maps take what is left, at a coarser stride if needed.
    @Test func outputBudgetKeepsThePointCloud() {
        typealias Plan = Solv3RAdapter.OutputPlan
        // 64 square views, depth maps on: the full maps (65 MB) cannot fit, so the cloud keeps 2 M points and the maps
        // every second pixel (16 MB)
        #expect(
            Solv3RAdapter.outputPlan(views: 64, height: 504, width: 504, candidates: 8_128_512, maxPoints: 2_000_000, depthMaps: true) == Plan(points: 2_000_000, depthStride: 2))
        #expect(
            Solv3RAdapter.outputPlan(views: 64, height: 378, width: 504, candidates: 6_096_384, maxPoints: 2_000_000, depthMaps: true) == Plan(points: 2_000_000, depthStride: 2))
        // the most points asked with maps on: half the budget goes to the cloud
        #expect(
            Solv3RAdapter.outputPlan(views: 64, height: 504, width: 504, candidates: 8_128_512, maxPoints: 4_000_000, depthMaps: true) == Plan(points: 2_092_646, depthStride: 2))
        // room for both at full resolution
        #expect(
            Solv3RAdapter.outputPlan(views: 32, height: 504, width: 504, candidates: 4_064_256, maxPoints: 2_000_000, depthMaps: true) == Plan(points: 2_000_000, depthStride: 1))
        #expect(Solv3RAdapter.outputPlan(views: 4, height: 378, width: 504, candidates: 381_024, maxPoints: 2_000_000, depthMaps: true) == Plan(points: 381_024, depthStride: 1))
        // without maps the cloud may take the whole budget
        #expect(
            Solv3RAdapter.outputPlan(views: 64, height: 504, width: 504, candidates: 8_128_512, maxPoints: 4_000_000, depthMaps: false) == Plan(points: 4_000_000, depthStride: nil)
        )
        for views in [2, 16, 64] {
            let plan = Solv3RAdapter.outputPlan(views: views, height: 504, width: 504, candidates: views * 254_016, maxPoints: 4_000_000, depthMaps: true)
            let stride = plan.depthStride ?? 0
            let maps = views * (((504 + stride - 1) / stride) * ((504 + stride - 1) / stride) * 4 + 512)
            #expect(plan.points * 15 + maps + 2048 * views + 4096 <= Solv3RAdapter.outputBudget && plan.points >= min(views * 254_016, 1_000_000))
        }
    }

    @Test func requestDefaultsAndLimits() throws {
        let two: JSONValue = [["path": "/a.jpg"], ["path": "/b.jpg"]]
        let r = try Solv3RAdapter.request(["images": two])
        #expect(r.stop == .paperAdaptive && r.keep == 0.5 && r.depthMaps && r.maxPoints == 2_000_000 && r.paths == ["/a.jpg", "/b.jpg"])
        #expect(try Solv3RAdapter.request(["images": two, "mode": "fixed"]).stop == .fixed(calls: 16))
        #expect(try Solv3RAdapter.request(["images": two, "mode": "fixed", "calls": 128]).stop == .fixed(calls: 128))
        #expect(try Solv3RAdapter.request(["images": two, "tolerance": 0.01, "max_calls": 32]).stop == .adaptive(tolerance: 0.01, minCalls: 4, maxCalls: 32))
        let many = JSONValue.array((0..<65).map { _ in ["path": "/a.jpg"] })
        for bad: JSONObject in [
            [:], ["images": [["path": "/a.jpg"]]], ["images": many], ["images": two, "mode": "streaming"], ["images": two, "keep": 0],
            ["images": two, "calls": 2.5, "mode": "fixed"], ["images": two, "max_calls": 3], ["images": [["path": "/a.jpg"], ["name": "b"]]]
        ] {
            #expect(throws: WorkerFailure.self) { try Solv3RAdapter.request(bad) }
        }
    }

    @Test func registryOffersSolv3RWithItsOwnFP16Cast() {
        let registration = GeometryWorker.registrations.first { $0.modelTypes.contains("solv3r") }
        #expect(registration?.conversion?.recipe == "cast:geometry-solv3r-v1")
        #expect(registration?.make().operations == ["reconstruct"])
        #expect(!Solv3RWeights.eligible("block.inj.weight", [768, 768]))
    }

    // MARK: GPU, no weights

    static func writeImage(_ url: URL, width: Int, height: Int, seed: Int, orientation: Int = 1) throws {
        var pixels = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let i = (y * width + x) * 4
                pixels[i] = UInt8((x * 7 + seed * 31) & 255); pixels[i + 1] = UInt8((y * 5 + seed * 17) & 255); pixels[i + 2] = UInt8(((x ^ y) + seed) & 255)
            }
        }
        let context = CGContext(
            data: &pixels, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(destination, context.makeImage()!, [kCGImagePropertyOrientation: orientation] as CFDictionary)
        #expect(CGImageDestinationFinalize(destination))
    }

    /// EXIF orientation 6 (rotate 90 degrees clockwise to view) turns a 40 x 20 file into a 20 x 40 upright image.
    @Test(.heavy, .enabled(if: ProcessInfo.processInfo.environment["ARSENAL_MLX_METALLIB"] != nil))
    func imagesAreReadUpright() throws {
        NativeRuntime.prepare()
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("solv3r-orient-\(UUID().uuidString).png")
        defer { try? FileManager.default.removeItem(at: url) }
        try Self.writeImage(url, width: 40, height: 20, seed: 1, orientation: 6)
        let rgb = try Solv3RAdapter.uprightRGB(url)
        #expect(rgb.shape == [40, 20, 3])
    }

    /// The whole request through the adapter with miniature random weights: four views in; a PLY, cameras.json and
    /// per-view depth out; adaptive and fixed stopping; cancellation stops it.
    @Test(.heavy, .enabled(if: ProcessInfo.processInfo.environment["ARSENAL_MLX_METALLIB"] != nil))
    func miniatureReconstructionWritesSceneCamerasAndDepth() throws {
        NativeRuntime.prepare()
        let previousLab = getenv("ARSENAL_NATIVE_LAB").map { String(cString: $0) }
        setenv("ARSENAL_NATIVE_LAB", "1", 1)
        defer { if let previousLab { setenv("ARSENAL_NATIVE_LAB", previousLab, 1) } else { unsetenv("ARSENAL_NATIVE_LAB") } }
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("solv3r-scenario-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let out = root.appendingPathComponent("out")
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        var images: [JSONValue] = []
        for i in 0..<4 {
            let url = root.appendingPathComponent("view\(i).png")
            try Self.writeImage(url, width: 64, height: 48, seed: i)
            images.append(["path": .string(url.path)])
        }
        let adapter = Solv3RAdapter()
        try adapter.load(
            NativeLoadContext(["model_dir": .string(root.path), "weights_dir": .string(root.path), "dtype": "fp16", "config": ["random_weights": true]]),
            cancellation: NativeCancellation())
        try NativeParameters.requireHalf(adapter.parameters)
        var events = 0
        let result = try adapter.run(
            "reconstruct", input: ["images": .array(images), "out_dir": .string(out.path), "mode": "fixed", "calls": 3], cancellation: NativeCancellation(),
            emit: { _ in events += 1 })
        let files = result["files"]?.array?.compactMap(\.object) ?? []
        let ids: [String?] = files.map { $0["id"]?.string }
        #expect(ids == ["scene", "cameras", "view-0", "view-1", "view-2", "view-3"])
        let mimes: [String?] = files.map { $0["mime"]?.string }
        let expectedMimes: [String?] = [
            "application/x-ply", "application/json", "application/octet-stream", "application/octet-stream", "application/octet-stream", "application/octet-stream"
        ]
        #expect(mimes == expectedMimes)
        #expect(result["calls"]?.number == 3 && events >= 5)
        #expect(result["invalid_pixels"]?.number == 0 && result["depth_stride"]?.number == 1)
        // lab size: long side 56 -> 42 x 56, half of each view's points kept
        #expect(result["model_size"] == [56, 42])
        let points = Int(result["points"]?.number ?? 0)
        #expect(points > 0 && points <= 4 * 42 * 56 / 2 + 4)
        let ply = try Data(contentsOf: out.appendingPathComponent("scene.ply"))
        let headerEnd = ply.range(of: Data("end_header\n".utf8))!
        #expect(String(decoding: ply[..<headerEnd.upperBound], as: UTF8.self).contains("element vertex \(points)\n"))
        #expect(ply.count - headerEnd.upperBound == points * 15)
        let cameras = try JSONSerialization.jsonObject(with: Data(contentsOf: out.appendingPathComponent("cameras.json"))) as? [String: Any]
        let views = cameras?["views"] as? [[String: Any]]
        #expect(views?.count == 4)
        #expect((views?[0]["c2w"] as? [[Double]])?.count == 4 && (views?[0]["K"] as? [[Double]])?.count == 3)
        #expect((views?[2]["image_size"] as? [Int]) == [64, 48])
        let maps = try MLX.loadArrays(url: out.appendingPathComponent("view-1.safetensors"))
        #expect(maps["depth"]?.shape == [42, 56] && maps["depth"]?.dtype == .float16 && maps["confidence"]?.shape == [42, 56])

        let adaptive = try adapter.run(
            "reconstruct", input: ["images": .array(Array(images.prefix(2))), "out_dir": .string(out.path), "max_calls": 5, "depth_maps": false],
            cancellation: NativeCancellation(), emit: { _ in })
        #expect((4...5).contains(Int(adaptive["calls"]?.number ?? 0)))
        #expect(adaptive["files"]?.array?.count == 2)

        let cancelled = NativeCancellation()
        cancelled.cancel()
        #expect(throws: WorkerFailure.self) {
            _ = try adapter.run("reconstruct", input: ["images": .array(images), "out_dir": .string(out.path)], cancellation: cancelled, emit: { _ in })
        }
    }
}
