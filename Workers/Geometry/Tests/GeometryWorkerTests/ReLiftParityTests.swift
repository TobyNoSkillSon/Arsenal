// SPDX-License-Identifier: MIT
import Foundation
import IntegrationKit
import MLX
import MLXNN
import ArsenalWire
import Testing
@testable import GeometryWorker
@testable import MLXReLift

/// Parity with the makers' PyTorch code, captured once by `Workers/Geometry/scripts/relift_capture.py` (see models/relift/log/001-port.md)
/// on MPS under FP16 autocast: AllTracker (aharley/alltracker @ c1ed462b, `Net(16)`, 4 iterations) on 24 frames of
/// ReLift's cartwheel demo at 256 x 232, and the corrector (ReLift @ 98b04254) on 2 x 256 synthetic lifted tracks of 48
/// frames. Heavy: RELIFT_PARITY_DIR holds the captures; RELIFT_TRACKER a folder with `alltracker.pth`, RELIFT_CORRECTOR a
/// folder with `released_checkpoint.pt`. Both are converted here by Get's own conversion. Each component gets the
/// reference's own input; tolerances are FP16's.
@Suite(.serialized)
struct ReLiftParityTests {
    static let env = ProcessInfo.processInfo.environment
    static var enabled: Bool { env["RELIFT_PARITY_DIR"] != nil && env["RELIFT_TRACKER"] != nil && env["RELIFT_CORRECTOR"] != nil }

    @discardableResult
    static func expectClose(_ name: String, _ candidate: MLXArray, _ reference: MLXArray, relative: Float = 1.0 / 32, cosine minimum: Float = 0.999) -> (Float, Float) {
        #expect(candidate.shape == reference.shape, "\(name) shape \(candidate.shape) != \(reference.shape)")
        let a = candidate.asType(.float32).reshaped([-1]), b = reference.asType(.float32).reshaped([-1])
        let cosine = ((a * b).sum() / (sqrt((a * a).sum()) * sqrt((b * b).sum()) + 1e-20)).item(Float.self)
        let rel = (sqrt(((a - b) * (a - b)).sum()) / (sqrt((b * b).sum()) + 1e-20)).item(Float.self)
        let maxAbs = abs(a - b).max().item(Float.self)
        print("PARITY \(name): relL2 \(rel) cosine \(cosine) maxAbs \(maxAbs)")
        #expect(cosine > minimum, "\(name) cosine \(cosine)")
        #expect(rel < relative, "\(name) relL2 \(rel)")
        return (rel, cosine)
    }

    /// Converts one released checkpoint as Get does and loads it into `module`.
    static func load(
        _ module: Module, from folder: String, ext: String, path: [String], expected: Int, name: @escaping (String) -> String?,
        map: @escaping (String, MLXArray) -> (String, MLXArray)?
    ) throws {
        let root = URL(fileURLWithPath: folder)
        let source = try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil).first { $0.pathExtension == ext }!
        let temporary = FileManager.default.temporaryDirectory.appendingPathComponent("relift-parity-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: temporary, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: temporary) }
        let file = temporary.appendingPathComponent("w.safetensors")
        try ReLiftAdapter.convert(source, path: path, expected: expected, name: name, into: file, half: .float16, cancellation: NativeCancellation())
        try NativeParameters.initializeRandom(module)
        _ = try NativePrecisionTier("fp16").load(module, archives: [file], map: map, eligible: ReLiftWeights.eligible)
        try NativeParameters.requireHalf(Dictionary(uniqueKeysWithValues: module.parameters().flattened()))
        module.train(false)
    }

    static func nchw(_ x: MLXArray) -> MLXArray { x.transposed(0, 2, 3, 1) }

    @Test(.heavy, .enabled(if: enabled))
    func correctorMatchesTheMakersCode() throws {
        NativeRuntime.prepare()
        let ref = try MLX.loadArrays(url: URL(fileURLWithPath: Self.env["RELIFT_PARITY_DIR"]!).appendingPathComponent("corrector.safetensors"))
        for key in ["feats", "anchor", "tokens0", "block0", "u", "x", "x_start"] { #expect(ref[key] != nil, "reference lacks \(key)") }
        let corrector = ReLiftCorrector(.released)
        try Self.load(
            corrector, from: Self.env["RELIFT_CORRECTOR"]!, ext: "pt", path: ["state_dict"], expected: ReLiftWeights.correctorTensorCount, name: ReLiftWeights.correctorName,
            map: ReLiftWeights.loadCorrector)
        let feats = ref["feats"]!, anchor = ref["anchor"]!
        #expect(feats.shape == [2, 48, 256, 14] && anchor.shape == [2, 256, 3])
        Self.expectClose("corrector tokens (embed + time + point)", corrector.tokens(feats, anchor: anchor), ref["tokens0"]!, relative: 1e-2, cosine: 0.9999)
        Self.expectClose("corrector block 0", corrector.blocks[0](ref["tokens0"]!.asType(.float16)), ref["block0"]!, relative: 1e-2, cosine: 0.9999)
        let u = corrector(feats, anchor: anchor)
        Self.expectClose("corrector output u", u, ref["u"]!)
        Self.expectClose("corrected trajectories x_start + u / S", ref["x_start"]! + u / ReLiftLift.featureScale, ref["x"]!, relative: 1e-3, cosine: 0.99999)
    }

    @Test(.heavy, .enabled(if: enabled))
    func allTrackerMatchesTheMakersCode() throws {
        NativeRuntime.prepare()
        let ref = try MLX.loadArrays(url: URL(fileURLWithPath: Self.env["RELIFT_PARITY_DIR"]!).appendingPathComponent("alltracker.safetensors"))
        for key in ["frames", "fmaps", "corr0", "flowfeat0", "flows8_w0", "flows8_w1", "visconfs8_w1", "flows", "visconf"] { #expect(ref[key] != nil, "reference lacks \(key)") }
        let net = AllTrackerNetwork(.released)
        try Self.load(
            net, from: Self.env["RELIFT_TRACKER"]!, ext: "pth", path: ["model"], expected: ReLiftWeights.trackerTensorCount, name: ReLiftWeights.trackerName,
            map: ReLiftWeights.loadTracker)
        let frames = ref["frames"]!
        #expect(frames.shape == [24, 232, 256, 3])
        let refFmaps = Self.nchw(ref["fmaps"]!) // (24, 32, 32, 256)

        // Encoder on the reference's normalised, padded frames.
        let mean = MLXArray([Float(0.485), 0.456, 0.406]), std = MLXArray([Float(0.229), 0.224, 0.225])
        let x = padded(((frames / 255) - mean) / std, widths: [0, .init((12, 12)), 0, 0], mode: .edge)
        Self.expectClose("encoder + dot_conv features", try net.features(x.asType(.float16)), refFmaps)

        // First window, first iteration, from the reference features.
        let f16 = refFmaps.asType(.float16), anchor = f16[0], window = f16[0..<16]
        let corr = AllTrackerCorrelation(anchor: anchor, targets: window, levels: 5, radius: 4)
        let grid = stacked(
            [
                broadcast(MLXArray(0..<32).asType(.float32).reshaped([1, 1, 32]), to: [16, 32, 32]),
                broadcast(MLXArray(0..<32).asType(.float32).reshaped([1, 32, 1]), to: [16, 32, 32])
            ], axis: -1)
        let refCorr = Self.nchw(ref["corr0"]!)
        Self.expectClose("correlation lookup (5 levels, radius 4)", corr.lookup(grid), refCorr, relative: 1e-2, cosine: 0.9999)
        let d = 128
        let flowfeat = broadcast(anchor[.newAxis, .ellipsis, ..<d], to: [16, 32, 32, d])
        let ctx = broadcast(anchor[.newAxis, .ellipsis, d...], to: [16, 32, 32, d]) + net.timeEmb[0].asType(.float16).reshaped([16, 1, 1, d])
        let update = net.updateBlock(
            flowfeat: flowfeat, ctxfeat: ctx, visconf: MLXArray.zeros([16, 32, 32, 2], type: Float16.self), corr: refCorr.asType(.float16),
            flow: MLXArray.zeros([16, 32, 32, 2], type: Float16.self), frames: 16)
        Self.expectClose("update block (first iteration)", update, Self.nchw(ref["flowfeat0"]!))

        // The whole forward from the frames: window states and the final tracks.
        let trace = AllTrackerTrace()
        let out = try net.track(frames, iters: 4, trace: trace)
        #expect(trace.flows8.count == 2)
        Self.expectClose("window 0 flows at 1/8", trace.flows8[0], Self.nchw(ref["flows8_w0"]!), relative: 0.05, cosine: 0.998)
        Self.expectClose("window 1 flows at 1/8", trace.flows8[1], Self.nchw(ref["flows8_w1"]!), relative: 0.05, cosine: 0.998)
        Self.expectClose("window 1 visibility logits at 1/8", trace.visconfs8[1], Self.nchw(ref["visconfs8_w1"]!), relative: 0.05, cosine: 0.998)
        // `flows` (T, 2, H, W) are displacements with frame 0 left as computed; the tracks are grid + flows with frame 0 zeroed.
        let refFlows = Self.nchw(ref["flows"]!)
        let gridFull = stacked(
            [broadcast(MLXArray(0..<256).asType(.float32).reshaped([1, 256]), to: [232, 256]), broadcast(MLXArray(0..<232).asType(.float32).reshaped([232, 1]), to: [232, 256])],
            axis: -1)
        let ownFlows = (out.tracks - gridFull)[1...]
        Self.expectClose("tracks (displacement, frames 1-23)", ownFlows, refFlows[1...], relative: 0.05, cosine: 0.998)
        let pixelError = sqrt(((ownFlows - refFlows[1...]) * (ownFlows - refFlows[1...])).sum(axis: -1))
        print(
            "PARITY tracks: mean endpoint difference \(pixelError.mean().item(Float.self)) px, 99th pct \(MLX.sorted(pixelError.reshaped([-1]))[Int(Double(pixelError.size) * 0.99)].item(Float.self)) px"
        )
        let refVis = Self.nchw(ref["visconf"]!)
        Self.expectClose("visibility", out.visibility, refVis[.ellipsis, 0], relative: 0.05, cosine: 0.998)
        Self.expectClose("confidence", out.confidence, refVis[.ellipsis, 1], relative: 0.05, cosine: 0.998)
        let agree = ((out.visibility .> ReLiftLift.visibilityGate) .== (refVis[.ellipsis, 0] .> ReLiftLift.visibilityGate)).asType(.float32).mean().item(Float.self)
        print("PARITY visibility gate (> 0.85) agreement \(agree)")
        #expect(agree > 0.99)
    }
}

/// One short run of the whole default path: video -> Solv3R + AllTracker + lift + corrector -> files. Heavy:
/// RELIFT_TRACKER / RELIFT_CORRECTOR as above, RELIFT_SOLV3R a jgkwak/solv3r snapshot folder, RELIFT_VIDEO a video;
/// RELIFT_OUT keeps the outputs.
@Suite(.serialized)
struct ReLiftEndToEndTests {
    static let env = ProcessInfo.processInfo.environment
    static let frames = Int(ProcessInfo.processInfo.environment["RELIFT_FRAMES"] ?? "48") ?? 48
    static var enabled: Bool { ReLiftParityTests.enabled && Self.env["RELIFT_SOLV3R"] != nil && Self.env["RELIFT_VIDEO"] != nil }

    @Test(.heavy, .enabled(if: enabled))
    func videoToTracks() throws {
        NativeRuntime.prepare()
        let fm = FileManager.default
        let temporary = fm.temporaryDirectory.appendingPathComponent("relift-e2e-" + UUID().uuidString)
        defer { try? fm.removeItem(at: temporary) }
        // Get converts plain files only: real copies of the pinned sources, outside the snapshot being written.
        func staged(_ name: String, from folder: String, keep: (URL) -> Bool) throws -> URL {
            let target = temporary.appendingPathComponent(name)
            try fm.createDirectory(at: target, withIntermediateDirectories: true)
            for file in try fm.contentsOfDirectory(at: URL(fileURLWithPath: folder).resolvingSymlinksInPath(), includingPropertiesForKeys: nil) where keep(file) {
                try fm.copyItem(at: file.resolvingSymlinksInPath(), to: target.appendingPathComponent(file.lastPathComponent))
            }
            return target
        }
        let source = try staged("source", from: Self.env["RELIFT_TRACKER"]!) { $0.pathExtension == "pth" }
        let corrector = try staged("corrector", from: Self.env["RELIFT_CORRECTOR"]!) { $0.pathExtension == "pt" }
        let depth = try staged("solv3r", from: Self.env["RELIFT_SOLV3R"]!) { $0.lastPathComponent == "solv3r.safetensors" }
        let snapshot = temporary.appendingPathComponent("snapshot")
        let request: JSONObject = [
            "src_dir": .string(source.path), "dst_dir": .string(snapshot.path), "dtype": "fp16", "group_size": 64, "recipe": "cast:geometry-relift-v1",
            "assets": ["relift-corrector": .string(corrector.path), "solv3r": .string(depth.path)]
        ]
        let receipt = try ReLiftAdapter.conversion.run(request, cancellation: NativeCancellation())
        print("E2E snapshot files: \(receipt["files"]?.array?.compactMap { $0.object?["path"]?.string } ?? [])")
        let adapter = ReLiftAdapter()
        try adapter.load(NativeLoadContext(["model_dir": .string(temporary.path), "weights_dir": .string(snapshot.path), "dtype": "fp16"]), cancellation: NativeCancellation())
        let out = Self.env["RELIFT_OUT"].map { URL(fileURLWithPath: $0) } ?? temporary.appendingPathComponent("out")
        try fm.createDirectory(at: out, withIntermediateDirectories: true)
        let start = Date()
        let result = try adapter.run(
            "track_points_3d",
            input: [
                "video": ["path": .string(Self.env["RELIFT_VIDEO"]!)], "max_frames": .number(Double(Self.frames)), "max_points": 4096,
                "out_dir": .string(out.path)
            ],
            cancellation: NativeCancellation(), emit: { _ in })
        print(
            "E2E \(String(format: "%.1f", Date().timeIntervalSince(start))) s (quick check, not a benchmark), peak \(Memory.peakMemory / 1_000_000) MB; result \(result.filter { $0.key != "files" })"
        )
        let tracks = try MLX.loadArrays(url: out.appendingPathComponent("tracks.safetensors"))
        let n = Int(result["points"]!.number!), t = Int(result["frames"]!.number!)
        #expect(t == Self.frames && n > 1000)
        let shape3d: [Int] = tracks["points_3d"]!.shape, shapeSeen: [Int] = tracks["visible"]!.shape, shapePoses: [Int] = tracks["camera_poses"]!.shape
        #expect(shape3d == [n, t, 3])
        #expect(shapeSeen == [n, t])
        #expect(shapePoses == [t, 4, 4])
        let p = tracks["points_3d"]!, raw = tracks["raw_3d"]!.asType(.float32)
        #expect(MLX.isFinite(p).all().item(Bool.self))
        // Where the tracker saw the point, the repair stays near the lift; frame 0 is the lift itself.
        let seen = tracks["visible"]!.asType(.float32)
        let gap = sqrt(((p - raw) * (p - raw)).sum(axis: -1))
        let scale = Float(result["depth_scale"]!.number!)
        let seenGap = ((gap * seen).sum() / seen.sum()).item(Float.self) / scale
        let frame0 = gap[0..., 0].mean().item(Float.self) / scale
        print("E2E observed \(result["observed_fraction"]!.number!), mean |corrected - lift| on observed cells \(seenGap) of the depth scale, frame 0 \(frame0)")
        #expect(seenGap < 0.1 && frame0 < 0.05)
        #expect(fm.fileExists(atPath: out.appendingPathComponent("preview.mp4").path))
    }
}
