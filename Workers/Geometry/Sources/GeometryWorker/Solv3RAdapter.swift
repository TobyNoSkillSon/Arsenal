// SPDX-License-Identifier: MIT
import CoreGraphics
import Foundation
import ImageIO
import IntegrationKit
import MLX
import MLXNN
import MLXSolv3R
import ArsenalWire

/// Solv3R: photos of one scene -> cameras, per-view depth and one coloured point cloud, solved by one looped block.
/// The released FP32 weights are cast once to FP16 at Get; the small output layers compute in float32 as upstream.
public final class Solv3RAdapter: NativeModel {
    public let architecture = "solv3r"
    public let operations: Set<String> = ["reconstruct"]
    public var peakBytes: Int { Memory.peakMemory }
    private var network: Solv3RNetwork?
    private var lab = false
    public var parameters: [String: MLXArray] { network.map { Dictionary(uniqueKeysWithValues: $0.parameters().flattened()) } ?? [:] }
    public init() {}

    public static let conversion = NativeConversion(recipe: "cast:geometry-solv3r-v1", eligible: Solv3RWeights.eligible)

    /// Files returned as URLs may total 4 GiB, but a client may ask for them inline, where the service holds 64 MiB in
    /// all; Solv3R's files stay under 60 MiB so both work.
    static let outputBudget = 60 * 1024 * 1024

    /// How the budget is shared: the point cloud first (its requested size, up to half the budget when depth maps are
    /// on, more when they leave room), then each view's depth and confidence at the finest pixel stride that fits
    /// (1 = every pixel, 2 = every second row and column, …), or none when not requested.
    struct OutputPlan: Equatable {
        var points: Int
        var depthStride: Int?
    }

    static func outputPlan(views s: Int, height h: Int, width w: Int, candidates: Int, maxPoints: Int, depthMaps: Bool) -> OutputPlan {
        let available = outputBudget - 2048 * s - 4096 // cameras.json and the PLY header
        let wanted = min(candidates, maxPoints)
        guard depthMaps else { return OutputPlan(points: min(wanted, available / 15), depthStride: nil) }
        func mapBytes(_ f: Int) -> Int { s * (((h + f - 1) / f) * ((w + f - 1) / f) * 4 + 512) }
        let points = min(wanted, max((available - mapBytes(1)) / 15, available / 2 / 15))
        let remaining = available - points * 15
        return OutputPlan(points: points, depthStride: (1...64).first { mapBytes($0) <= remaining })
    }
    static let maxViews = 64

    public func load(_ context: NativeLoadContext, cancellation: NativeCancellation) throws {
        try cancellation.check()
        guard context.precision == "fp16" else { throw failure("Solv3R ships its FP16 format only.") }
        lab = context.randomWeights
        let module = Solv3RNetwork(lab ? .lab : .released)
        try NativeParameters.initializeRandom(module)
        if !context.randomWeights {
            let files = try FileManager.default.contentsOfDirectory(at: context.weights, includingPropertiesForKeys: nil).filter { $0.pathExtension == "safetensors" }
            guard !files.isEmpty else { throw failure("The verified snapshot contains no safetensors checkpoint.") }
            _ = try NativePrecisionTier("fp16").load(module, archives: files, map: Solv3RWeights.load, eligible: Solv3RWeights.eligible)
        }
        try NativeParameters.requireHalf(parameters)
        module.train(false)
        network = module
        try cancellation.check()
    }

    struct Request: Equatable {
        var paths: [String]
        var stop: Solv3RStop
        var keep: Double
        var depthMaps: Bool
        var maxPoints: Int
    }

    static func request(_ input: JSONObject) throws -> Request {
        func number(_ key: String, _ fallback: Double, _ range: ClosedRange<Double>, integer: Bool = false) throws -> Double {
            guard let value = input[key] else { return fallback }
            guard let n = value.number, n.isFinite, range.contains(n), !integer || n.rounded(.towardZero) == n else {
                throw WorkerFailure(code: "invalid_request", message: "Solv3R \(key) must be \(integer ? "an integer" : "a number") in \(range.lowerBound)...\(range.upperBound).")
            }
            return n
        }
        guard let images = input["images"]?.array else { throw WorkerFailure(code: "invalid_request", message: "reconstruct needs an images array.") }
        let paths = images.compactMap { $0.object?["path"]?.string }
        guard paths.count == images.count else { throw WorkerFailure(code: "invalid_request", message: "Each view needs an image path.") }
        guard (2...maxViews).contains(paths.count) else {
            throw WorkerFailure(code: "invalid_request", message: "Solv3R solves 2 to \(maxViews) views at once; got \(paths.count).")
        }
        let mode = input["mode"]?.string ?? "adaptive"
        let stop: Solv3RStop
        switch mode {
        case "adaptive":
            let maxCalls = Int(try number("max_calls", 64, 4...256, integer: true))
            stop = .adaptive(tolerance: try number("tolerance", 0.02, 0.001...0.5), minCalls: 4, maxCalls: maxCalls)
        case "fixed":
            stop = .fixed(calls: Int(try number("calls", 16, 1...256, integer: true)))
        default:
            throw WorkerFailure(code: "invalid_request", message: "Solv3R mode must be adaptive or fixed.")
        }
        return Request(
            paths: paths, stop: stop, keep: try number("keep", 0.5, 0.01...1), depthMaps: input["depth_maps"]?.bool ?? true,
            maxPoints: Int(try number("max_points", 2_000_000, 1000...4_000_000, integer: true)))
    }

    public func run(_ operation: String, input: JSONObject, cancellation: NativeCancellation, emit: (WireFrame) throws -> Void) throws -> JSONObject {
        guard operation == "reconstruct", let network else { throw WorkerFailure(code: "not_loaded", message: "Load Solv3R before reconstructing.") }
        guard let output = input["out_dir"]?.string else { throw failure("reconstruct requires an output directory.") }
        let request = try Self.request(input)
        let root = URL(fileURLWithPath: output)
        func progress(_ label: String, _ fraction: Double) {
            try? emit(.json(["event": "progress", "message": .string(label), "label": .string(label), "step": .number((fraction * 100).rounded()), "total": 100]))
        }

        // Images: upright (EXIF), long side 504, sides multiples of 14; every view takes the first one's size.
        var images: [MLXArray] = [], originals: [(Int, Int)] = [], stretched: [String] = []
        var size: (height: Int, width: Int)?
        for path in request.paths {
            try cancellation.check()
            let rgb = try Self.uprightRGB(URL(fileURLWithPath: path))
            let own = Solv3RResample.modelSize(height: rgb.dim(0), width: rgb.dim(1), longSide: lab ? 56 : 504)
            if let size, size != own { stretched.append(URL(fileURLWithPath: path).lastPathComponent) }
            let target = size ?? own
            size = target
            originals.append((rgb.dim(1), rgb.dim(0)))
            let resized = Solv3RResample.resizeImage(rgb, height: target.height, width: target.width)
            eval(resized)
            images.append(resized)
        }
        guard let size else { throw failure("No images.") }
        let batch = stacked(images, axis: 0)
        progress("Encoding views", 0.02)
        let tokens = try network.encodeImages(batch, checkpoint: { try cancellation.check() })
        let ctx = network.context(tokens: tokens, height: size.height, width: size.width)
        let budget: Int
        switch request.stop {
        case .adaptive(_, _, let maxCalls): budget = maxCalls
        case .fixed(let calls): budget = calls
        }
        let solve = try network.solve(ctx, stop: request.stop) { call, change in
            try cancellation.check()
            progress(change.map { String(format: "Solving: call %d, change %.3f", call, $0) } ?? "Solving: call \(call)", 0.1 + 0.75 * Double(call - 1) / Double(max(1, budget)))
        }
        progress("Decoding depth and cameras", 0.86)
        let out = try network.decode(solve.state, ctx, checkpoint: { try cancellation.check() })
        try cancellation.check()

        // Validate before writing anything.
        let s = request.paths.count, h = size.height, w = size.width, pixels = h * w
        let depth = out.depth.asArray(Float.self), confidence = out.confidence.asArray(Float.self)
        let points = out.points.asArray(Float.self), pose = out.poseEncoding.asArray(Float.self)
        guard depth.count == s * pixels, confidence.count == s * pixels, points.count == 3 * s * pixels, pose.count == 9 * s else {
            throw WorkerFailure(code: "invalid_model_output", message: "Solv3R returned outputs of the wrong size.")
        }
        // A pixel with non-finite or non-positive depth, non-finite confidence or a non-finite point is left out of the
        // cloud; only non-finite cameras or a view without one usable pixel fail the request.
        guard pose.allSatisfy(\.isFinite) else { throw WorkerFailure(code: "invalid_model_output", message: "Solv3R returned non-finite cameras.") }
        let cameras = (0..<s).map { Solv3RCamera(poseEncoding: pose[(9 * $0)..<(9 * $0 + 9)].map(Double.init), height: h, width: w) }
        let colours = (batch * 255).round().asType(.uint8).asArray(UInt8.self)

        // Point cloud: each view's most confident `keep` fraction, thinned evenly to fit the output budget.
        var chosen: [Int] = [], invalid = 0
        for v in 0..<s {
            try cancellation.check()
            let range = (v * pixels)..<((v + 1) * pixels)
            let selection = Solv3RExport.confidentIndices(
                points: Array(points[(3 * range.lowerBound)..<(3 * range.upperBound)]), confidence: Array(confidence[range]), depth: Array(depth[range]),
                keep: request.keep)
            guard selection.valid > 0 else {
                let name = URL(fileURLWithPath: request.paths[v]).lastPathComponent
                throw WorkerFailure(code: "invalid_model_output", message: "Solv3R returned no usable pixel for view \(v) (\(name)).")
            }
            invalid += pixels - selection.valid
            chosen.append(contentsOf: selection.indices.map { $0 + range.lowerBound })
        }
        let plan = Self.outputPlan(views: s, height: h, width: w, candidates: chosen.count, maxPoints: request.maxPoints, depthMaps: request.depthMaps)
        let kept = Solv3RExport.thinned(chosen.count, limit: plan.points).map { chosen[$0] }
        var xyz = [Float](), rgb = [UInt8]()
        xyz.reserveCapacity(kept.count * 3); rgb.reserveCapacity(kept.count * 3)
        for i in kept {
            xyz.append(contentsOf: points[(3 * i)..<(3 * i + 3)]); rgb.append(contentsOf: colours[(3 * i)..<(3 * i + 3)])
        }

        try cancellation.check()
        var files: [JSONValue] = []
        let ply = root.appendingPathComponent("scene.ply")
        try Solv3RExport.plyData(xyz: xyz, rgb: rgb).write(to: ply)
        files.append(.object(try NativeMedia.file(ply, root: root, mime: "application/x-ply", id: "scene")))

        var views: [JSONValue] = []
        for v in 0..<s {
            var view: JSONObject = [
                "index": .number(Double(v)), "name": .string(URL(fileURLWithPath: request.paths[v]).lastPathComponent),
                "image_size": [.number(Double(originals[v].0)), .number(Double(originals[v].1))],
                "c2w": .array(cameras[v].c2w.map { .array($0.map { .number($0) }) }),
                "K": .array(cameras[v].k.map { .array($0.map { .number($0) }) })
            ]
            if let stride = plan.depthStride {
                try cancellation.check()
                let file = root.appendingPathComponent("view-\(v).safetensors")
                // Every `stride`-th row and column; FP16 holds values up to 65,504 (larger ones are clipped).
                func map(_ x: MLXArray) -> MLXArray { clip(x[.stride(by: stride), .stride(by: stride)], max: Float(65504)).asType(.float16) }
                try MLX.save(arrays: ["depth": map(out.depth[v]), "confidence": map(out.confidence[v])], url: file)
                files.append(.object(try NativeMedia.file(file, root: root, mime: "application/octet-stream", id: "view-\(v)")))
                view["file_id"] = .string("view-\(v)")
                view["depth_stride"] = .number(Double(stride))
            }
            views.append(.object(view))
        }
        let modelSize: JSONValue = [.number(Double(w)), .number(Double(h))]
        let camerasJSON: JSONObject = [
            "convention": "camera_to_world, OpenCV axes (x right, y down, z forward), world frame of view 0, relative scale",
            "model_size": modelSize, "views": .array(views)
        ]
        let camerasFile = root.appendingPathComponent("cameras.json")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(JSONValue.object(camerasJSON)).write(to: camerasFile)
        files.insert(.object(try NativeMedia.file(camerasFile, root: root, mime: "application/json", id: "cameras")), at: 1)
        progress("Done", 1)
        var result: JSONObject = [
            "files": .array(files), "views": .array(views), "model_size": modelSize,
            "calls": .number(Double(solve.calls)), "converged": .bool(solve.converged), "last_change": .number(solve.changes.last ?? 0),
            "points": .number(Double(kept.count)), "confident_points": .number(Double(chosen.count)), "scale": "relative",
            "invalid_pixels": .number(Double(invalid))
        ]
        if let stride = plan.depthStride { result["depth_stride"] = .number(Double(stride)) }
        if !stretched.isEmpty { result["stretched"] = .array(stretched.map { .string($0) }) }
        return result
    }

    public func unload() { network = nil; Memory.clearCache() }

    private func failure(_ text: String) -> WorkerFailure { WorkerFailure(code: "invalid_request", message: text) }

    /// RGB in [0, 1], `(H, W, 3)`, upright as a viewer shows it (EXIF orientation applied, as `ImageOps.exif_transpose`).
    static func uprightRGB(_ url: URL) throws -> MLXArray {
        let raw = try NativeMedia.image(url)
        var image = raw
        if let source = CGImageSourceCreateWithURL(url as CFURL, nil),
            let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
            let orientation = properties[kCGImagePropertyOrientation] as? Int, orientation != 1,
            let upright = CGImageSourceCreateThumbnailAtIndex(
                source, 0,
                [
                    kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                    kCGImageSourceThumbnailMaxPixelSize: max(raw.width, raw.height), kCGImageSourceShouldCacheImmediately: true
                ] as CFDictionary)
        {
            image = upright
        }
        let width = image.width, height = image.height
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let space = image.colorSpace.flatMap { $0.model == .rgb ? $0 : nil } ?? CGColorSpace(name: CGColorSpace.sRGB)!
        guard
            let context = CGContext(
                data: &rgba, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4, space: space,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else { throw WorkerFailure(code: "invalid_request", message: "Cannot decode RGB pixels.") }
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        let bytes = MLXArray(rgba, [height, width, 4])
        return bytes[0..., 0..., ..<3].asType(.float32) / 255
    }
}
