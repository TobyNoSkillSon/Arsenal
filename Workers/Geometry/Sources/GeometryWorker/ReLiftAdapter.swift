// SPDX-License-Identifier: MIT
import Foundation
import IntegrationKit
import MLX
import MLXNN
import MLXReLift
import MLXSolv3R
import ModelPrecision
import ArsenalWire

/// ReLift: a video -> 3-D trajectories of points of its first frame, through occlusion. Solv3R gives depth and cameras
/// of every frame (in windows of at most 32 frames that share the first one), AllTracker the dense 2-D tracks; tracked
/// pixels are lifted along their camera rays and ReLift's corrector repairs and completes the lifted trajectories. All
/// three networks run FP16 (the FP32 releases are cast once at Get); flows, rays and trajectories stay float32.
public final class ReLiftAdapter: NativeModel {
    public let architecture = "relift"
    public let operations: Set<String> = ["track_points_3d"]
    public var peakBytes: Int { Memory.peakMemory }
    private var tracker: AllTrackerNetwork?
    private var corrector: ReLiftCorrector?
    private var depth: Solv3RNetwork?
    private var lab = false
    public var parameters: [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (prefix, module) in [("tracker.", tracker as Module?), ("corrector.", corrector), ("depth.", depth)] {
            guard let module else { continue }
            for (k, v) in module.parameters().flattened() { out[prefix + k] = v }
        }
        return out
    }
    public init() {}

    /// Snapshot layout after Get: the tracker and corrector in their PyTorch names (FP16), Solv3R cast to FP16 as its own
    /// folder does, under `components/solv3r`.
    public static let trackerFile = "alltracker.safetensors", correctorFile = "components/relift-corrector/corrector.safetensors", depthDirectory = "components/solv3r"
    /// `[[asset]]` ids of the folder.
    public static let depthAsset = "solv3r", correctorAsset = "relift-corrector"
    /// Frames per Solv3R solve (32 views peak at about 4.6 GB in Solv3R's own smoke).
    static let geometryWindow = 32

    /// Get: `alltracker.pth` (`model`) and `released_checkpoint.pt` (`state_dict`) read without executing their pickles,
    /// cast to FP16 with their counts and shapes checked; Solv3R's FP32 safetensors cast to FP16.
    public static var conversion: NativeConversion {
        NativeConversion(recipe: "cast:geometry-relift-v1") { context, cancellation in
            guard context.bits == nil, context.precision == "fp16" else { throw PrecisionError("ReLift ships its FP16 format only") }
            func checkpoint(_ root: URL, _ ext: String) throws -> URL {
                let found = try NativeConversionContext.files(in: root).filter { $0.hasSuffix(ext) }
                guard found.count == 1 else { throw PrecisionError("Expected one \(ext) checkpoint in \(root.lastPathComponent)") }
                return root.appendingPathComponent(found[0])
            }
            try convert(
                checkpoint(context.source, ".pth"), path: ["model"], expected: ReLiftWeights.trackerTensorCount, name: ReLiftWeights.trackerName,
                into: context.destination.appendingPathComponent(trackerFile), half: context.half, cancellation: cancellation)
            guard let correctorSource = context.assets[correctorAsset] else { throw PrecisionError("Missing component asset " + correctorAsset) }
            try FileManager.default.createDirectory(
                at: context.destination.appendingPathComponent(correctorFile).deletingLastPathComponent(), withIntermediateDirectories: true)
            try convert(
                checkpoint(correctorSource, ".pt"), path: ["state_dict"], expected: ReLiftWeights.correctorTensorCount, name: ReLiftWeights.correctorName,
                into: context.destination.appendingPathComponent(correctorFile), half: context.half, cancellation: cancellation)
            guard let depthSource = context.assets[depthAsset] else { throw PrecisionError("Missing component asset " + depthAsset) }
            try context.convertTree(from: depthSource, into: depthDirectory, cancellation: cancellation, eligible: { _, _ in false })
            return try context.receipt(cancellation: cancellation)
        }
    }

    /// One `torch.save` state dict -> one FP16 safetensors file under the checkpoint's own names; every name must map.
    static func convert(_ file: URL, path: [String], expected: Int, name: (String) -> String?, into output: URL, half: DType, cancellation: NativeCancellation) throws {
        let archive = try TorchCheckpoint(file)
        let tensors = try archive.tensors(at: path)
        guard tensors.count == expected else { throw PrecisionError("\(file.lastPathComponent): \(tensors.count) tensors, expected \(expected)") }
        let unmapped = tensors.keys.filter { name($0) == nil }.sorted()
        guard unmapped.isEmpty else { throw PrecisionError("Unknown tensors in \(file.lastPathComponent): " + unmapped.prefix(4).joined(separator: ", ")) }
        _ = try StreamedPrecision.convert(
            keys: tensors.keys.sorted(),
            read: { key in
                try cancellation.check(); return try archive.array(tensors[key]!)
            }, to: output, half: half,
            eligible: { _, _ in false })
    }

    public func load(_ context: NativeLoadContext, cancellation: NativeCancellation) throws {
        try cancellation.check()
        guard context.precision == "fp16" else { throw WorkerFailure(code: "invalid_request", message: "ReLift ships its FP16 format only.") }
        lab = context.randomWeights
        let tracker = AllTrackerNetwork(lab ? .lab : .released)
        let corrector = ReLiftCorrector(lab ? .lab : .released)
        let depth = Solv3RNetwork(lab ? .lab : .released)
        for module in [tracker, corrector, depth] as [Module] { try NativeParameters.initializeRandom(module) }
        if !lab {
            let tier = try NativePrecisionTier("fp16")
            func file(_ relative: String) throws -> URL {
                let url = context.weights.appendingPathComponent(relative)
                guard FileManager.default.fileExists(atPath: url.path) else {
                    throw WorkerFailure(code: "missing_asset", message: "The ReLift snapshot lacks \(relative); Get it again.")
                }
                return url
            }
            _ = try tier.load(tracker, archives: [try file(Self.trackerFile)], map: ReLiftWeights.loadTracker, eligible: ReLiftWeights.eligible)
            try cancellation.check()
            _ = try tier.load(corrector, archives: [try file(Self.correctorFile)], map: ReLiftWeights.loadCorrector, eligible: ReLiftWeights.eligible)
            try cancellation.check()
            let depthFiles = try FileManager.default.contentsOfDirectory(at: try file(Self.depthDirectory), includingPropertiesForKeys: nil).filter {
                $0.pathExtension == "safetensors"
            }
            guard !depthFiles.isEmpty else { throw WorkerFailure(code: "missing_asset", message: "The ReLift snapshot lacks Solv3R.") }
            _ = try tier.load(depth, archives: depthFiles, map: Solv3RWeights.load, eligible: Solv3RWeights.eligible)
        }
        for module in [tracker, corrector, depth] as [Module] { module.train(false) }
        self.tracker = tracker; self.corrector = corrector; self.depth = depth
        try NativeParameters.requireHalf(parameters)
        try cancellation.check()
    }

    public func unload() { tracker = nil; corrector = nil; depth = nil; Memory.clearCache() }

    // MARK: - Request

    /// Files may be returned inline, where the service holds 64 MiB in all: tracks stay under 56 MiB.
    static let outputBudget = 56 * 1024 * 1024
    /// Bytes per track and frame in tracks.safetensors: points_3d 12, raw_3d 6, points_2d 8, visibility 2, visible 1.
    static let bytesPerCell = 29
    static let maxFrames = 84

    struct Request: Equatable {
        var path: String
        var start: Int, step: Int, frames: Int
        var points: [(x: Double, y: Double)]?
        var maxPoints: Int
        var gridStep: Int?
        var preview: Bool
        static func == (a: Request, b: Request) -> Bool {
            a.path == b.path && a.start == b.start && a.step == b.step && a.frames == b.frames && a.maxPoints == b.maxPoints
                && a.gridStep == b.gridStep && a.preview == b.preview && a.points?.map { [$0.x, $0.y] } == b.points?.map { [$0.x, $0.y] }
        }
    }

    static func invalid(_ message: String) -> WorkerFailure { WorkerFailure(code: "invalid_request", message: message) }

    static func request(_ input: JSONObject) throws -> Request {
        func integer(_ key: String, _ fallback: Int, _ range: ClosedRange<Int>) throws -> Int {
            guard let value = input[key] else { return fallback }
            guard let n = value.number, n.isFinite, n.rounded() == n, range.contains(Int(n)) else {
                throw invalid("ReLift \(key) must be an integer in \(range.lowerBound)...\(range.upperBound).")
            }
            return Int(n)
        }
        guard let path = input["video"]?.object?["path"]?.string, !path.isEmpty else { throw invalid("track_points_3d needs a video path.") }
        var points: [(Double, Double)]?
        if let list = input["points"] {
            guard let items = list.array, (1...16384).contains(items.count) else { throw invalid("points must list 1 to 16384 points.") }
            points = try items.map { item in
                guard let x = item.object?["x"]?.number, let y = item.object?["y"]?.number, (0...1).contains(x), (0...1).contains(y) else {
                    throw invalid("Each point needs x and y in 0...1 of the first frame.")
                }
                return (x, y)
            }
        }
        let grid: Int? = input["grid_step"] == nil ? nil : try integer("grid_step", 8, 1...64)
        if points != nil, grid != nil { throw invalid("Give points or grid_step, not both.") }
        return Request(
            path: path, start: try integer("start_frame", 0, 0...1_000_000), step: try integer("frame_step", 1, 1...30),
            frames: try integer("max_frames", 48, 3...maxFrames),
            points: points, maxPoints: try integer("max_points", 4096, 1...65536), gridStep: grid, preview: input["preview"]?.bool ?? true)
    }

    /// Grid pixels of frame 0 to track: the requested points (nearest grid pixel, duplicates kept once) or every
    /// `step`-th pixel from `step / 2`, the step growing until the count fits `maxPoints` and the output budget.
    static func queries(_ request: Request, width w: Int, height h: Int, frames t: Int) -> [Int] {
        let budget = Swift.max(1, outputBudget / (bytesPerCell * t + 8))
        if let points = request.points {
            var seen = Set<Int>(), out: [Int] = []
            for p in points {
                let x = Swift.min(Swift.max(Int((p.x * Double(w) - 0.5).rounded()), 0), w - 1)
                let y = Swift.min(Swift.max(Int((p.y * Double(h) - 0.5).rounded()), 0), h - 1)
                if seen.insert(y * w + x).inserted { out.append(y * w + x) }
            }
            return Array(out.prefix(budget))
        }
        let cap = Swift.min(request.maxPoints, budget)
        var step = request.gridStep ?? 1
        func grid(_ s: Int) -> [Int] {
            stride(from: s / 2, to: h, by: s).flatMap { y in stride(from: s / 2, to: w, by: s).map { y * w + $0 } }
        }
        while grid(step).count > cap { step += 1 }
        return grid(step)
    }

    // MARK: - Run

    public func run(_ operation: String, input: JSONObject, cancellation: NativeCancellation, emit: (WireFrame) throws -> Void) throws -> JSONObject {
        guard operation == "track_points_3d", let tracker, let corrector, let depth else {
            throw WorkerFailure(code: "not_loaded", message: "Load ReLift before tracking.")
        }
        guard let output = input["out_dir"]?.string else { throw Self.invalid("track_points_3d requires an output directory.") }
        let request = try Self.request(input)
        let root = URL(fileURLWithPath: output)
        func progress(_ label: String, _ fraction: Double) {
            try? emit(.json(["event": "progress", "message": .string(label), "label": .string(label), "step": .number((fraction * 100).rounded()), "total": 100]))
        }

        progress("Reading frames", 0)
        let frames = try ReLiftMedia.frames(URL(fileURLWithPath: request.path), start: request.start, step: request.step, count: request.frames, cancellation: cancellation)
        guard frames.count >= 3 else { throw Self.invalid("ReLift needs at least 3 frames from start_frame; the video gave \(frames.count).") }
        let t = frames.count, vw = frames[0].width, vh = frames[0].height

        // Solv3R's grid: long side 504, sides multiples of 14 (its antialiased bilinear resize); AllTracker tracks the same
        // frames, rounded to 8-bit values as the makers' tracker reads them.
        let size = Solv3RResample.modelSize(height: vh, width: vw, longSide: lab ? 126 : 504)
        let h = size.height, w = size.width
        guard Swift.min(h, w) >= 70 else { throw Self.invalid("The video is too narrow for ReLift (grid \(w)x\(h)).") }
        var resized: [MLXArray] = []
        for frame in frames {
            try cancellation.check()
            let rgb = MLXArray(frame.rgb, [frame.height, frame.width, 3]).asType(.float32) / 255
            let r = Solv3RResample.resizeImage(rgb, height: h, width: w)
            eval(r)
            resized.append(r)
        }
        let unit = stacked(resized, axis: 0)
        resized.removeAll()
        let images = MLX.round(unit * 255)

        progress("Depth and cameras", 0.05)
        let geometry = try ReLiftGeometry.solve(
            depth, frames: unit, window: lab ? 4 : Self.geometryWindow, stop: lab ? .fixed(calls: 2) : .paperAdaptive,
            checkpoint: { try cancellation.check() }, progress: { progress("Depth and cameras", 0.05 + 0.2 * $0) })
        let depthValues = geometry.depth, poses = geometry.poses, intrinsics = geometry.intrinsics
        try cancellation.check()

        progress("Tracking pixels", 0.25)
        let tracked = try tracker.track(images, iters: 4, checkpoint: { try cancellation.check() })
        let trackValues = tracked.tracks.asArray(Float.self), visValues = tracked.visibility.asArray(Float.self)
        Memory.clearCache()

        // The tracks of the query pixels, and their rays.
        let query = Self.queries(request, width: w, height: h, frames: t)
        let n = query.count
        var tracks = [Float](repeating: 0, count: t * n * 2), visibility = [Float](repeating: 0, count: t * n)
        for f in 0..<t {
            for (j, pixel) in query.enumerated() {
                tracks[(f * n + j) * 2] = trackValues[(f * h * w + pixel) * 2]
                tracks[(f * n + j) * 2 + 1] = trackValues[(f * h * w + pixel) * 2 + 1]
                let v = visValues[f * h * w + pixel]
                visibility[f * n + j] = v.isFinite ? v : 0
            }
        }
        let lifted = ReLiftLift.rays(tracks: tracks, count: n, depth: depthValues, height: h, width: w, intrinsics: intrinsics, poses: poses)
        let scale = ReLiftLift.scale(referenceDepth: Array(depthValues[0..<(h * w)]))

        // The corrector over every query pixel with a valid reference range, in random groups of 1024, 8 groups a pass.
        progress("Repairing trajectories", 0.6)
        var points = [Float](repeating: 0, count: n * t * 3), raw = [Float](repeating: 0, count: n * t * 3)
        var observed = [Bool](repeating: false, count: n * t)
        for j in 0..<n {
            for f in 0..<t {
                let r = lifted.distance[f * n + j]
                observed[j * t + f] = f == 0 || (visibility[f * n + j] > ReLiftLift.visibilityGate && r > 0)
                for i in 0..<3 { points[(j * t + f) * 3 + i] = lifted.origin[f * 3 + i] + lifted.direction[(f * n + j) * 3 + i] * r }
            }
        }
        raw = points
        let valid = (0..<n).filter { lifted.distance[$0] > 0 }
        let group = lab ? 16 : 1024
        let passes = ReLiftLift.passes(ReLiftLift.shuffled(valid), group: group, batch: 8)
        for (index, pass) in passes.enumerated() {
            try cancellation.check()
            let batch = ReLiftLift.batch(lifted, visibility: visibility, frames: t, count: n, groups: pass, chunk: corrector.config.chunk, scale: scale)
            let b = batch.groups, g = batch.tracks, tp = batch.padded
            let u = corrector(MLXArray(batch.features, [b, tp, g, 14]), anchor: MLXArray(batch.anchor, [b, g, 3]))
            let corrected = (MLXArray(batch.start, [b, tp, g, 3]) + u / ReLiftLift.featureScale) * scale
            let values = corrected.asArray(Float.self)
            for bi in 0..<b {
                for (gi, track) in pass[bi].enumerated() {
                    for f in 0..<t {
                        let s = ((bi * tp + f) * g + gi) * 3
                        for i in 0..<3 {
                            points[(track * t + f) * 3 + i] = values[s + i].isFinite ? values[s + i] : 0
                            raw[(track * t + f) * 3 + i] = batch.start[s + i] * scale
                        }
                    }
                }
            }
            progress("Repairing trajectories", 0.6 + 0.3 * Double(index + 1) / Double(passes.count))
        }

        // Outputs in the video's own pixels: grid pixel centres map to video pixel centres.
        let sx = Float(vw) / Float(w), sy = Float(vh) / Float(h)
        func toVideo(_ x: Float, _ y: Float) -> (Float, Float) { ((x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5) }
        var points2d = [Float](repeating: 0, count: n * t * 2), queryXY = [Float](repeating: 0, count: n * 2)
        var visible = [UInt8](repeating: 0, count: n * t), visHalf = [Float](repeating: 0, count: n * t)
        for j in 0..<n {
            let q = toVideo(Float(query[j] % w), Float(query[j] / w))
            queryXY[j * 2] = q.0; queryXY[j * 2 + 1] = q.1
            for f in 0..<t {
                let p = toVideo(tracks[(f * n + j) * 2], tracks[(f * n + j) * 2 + 1])
                points2d[(j * t + f) * 2] = p.0; points2d[(j * t + f) * 2 + 1] = p.1
                visible[j * t + f] = observed[j * t + f] ? 1 : 0
                visHalf[j * t + f] = visibility[f * n + j]
            }
        }
        let relative = ReLiftLift.relativePoses(poses)
        let videoK = intrinsics.map { k -> [Float] in
            [k[0] * sx, 0, (k[2] + 0.5) * sx - 0.5, 0, k[4] * sy, (k[5] + 0.5) * sy - 0.5, 0, 0, 1]
        }
        try cancellation.check()
        let tracksFile = root.appendingPathComponent("tracks.safetensors")
        try MLX.save(
            arrays: [
                "points_3d": MLXArray(points, [n, t, 3]), "raw_3d": MLXArray(raw, [n, t, 3]).asType(.float16),
                "points_2d": MLXArray(points2d, [n, t, 2]), "visibility": MLXArray(visHalf, [n, t]).asType(.float16),
                "visible": MLXArray(visible, [n, t]), "query": MLXArray(queryXY, [n, 2]),
                "camera_poses": MLXArray(relative.flatMap { $0 }, [t, 4, 4]), "intrinsics": MLXArray(videoK.flatMap { $0 }, [t, 3, 3]),
                "times": MLXArray(frames.map { Float($0.time) }, [t])
            ], url: tracksFile)
        var files: [JSONValue] = [.object(try NativeMedia.file(tracksFile, root: root, mime: "application/octet-stream", id: "tracks"))]

        let times = frames.map(\.time)
        let fps = t > 1 && times[t - 1] > times[0] ? Double(t - 1) / (times[t - 1] - times[0]) : 30
        if request.preview {
            progress("Drawing the preview", 0.92)
            let shown = ReLiftLift.shuffled(Array(0..<n), seed: 1).prefix(600).sorted()
            let previewFile = root.appendingPathComponent("preview.mp4")
            try ReLiftMedia.writePreview(
                to: previewFile, frames: frames, points: shown.flatMap { j in points[(j * t * 3)..<((j + 1) * t * 3)] },
                observed: shown.flatMap { j in observed[(j * t)..<((j + 1) * t)] }, count: shown.count,
                query: shown.flatMap { [queryXY[$0 * 2], queryXY[$0 * 2 + 1]] }, poses: relative, intrinsics: videoK, fps: fps, cancellation: cancellation)
            files.append(.object(try NativeMedia.file(previewFile, root: root, mime: "video/mp4", id: "preview")))
        }
        progress("Done", 1)
        let observedFraction = Double(visible.reduce(0) { $0 + Int($1) }) / Double(Swift.max(1, n * t))
        return [
            "files": .array(files), "frames": .number(Double(t)), "points": .number(Double(n)),
            "frame_indices": .array(frames.map { .number(Double($0.index)) }),
            "video_size": [.number(Double(vw)), .number(Double(vh))], "grid_size": [.number(Double(w)), .number(Double(h))],
            "fps": .number(fps), "scale": "relative", "depth_scale": .number(Double(scale)),
            "observed_fraction": .number(observedFraction), "solver_calls": .array(geometry.calls.map { .number(Double($0)) }), "invalid_points": .number(Double(n - valid.count)),
            "convention":
                "points_3d [N, T, 3] in the first frame's camera (OpenCV axes: x right, y down, z forward), relative scale; camera_poses map that frame to each frame's camera; points_2d, query and intrinsics in video pixels"
        ]
    }
}
