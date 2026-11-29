// SPDX-License-Identifier: MIT
import Foundation
import IntegrationKit
import RelayVSRNative
import FlashVSRNative
import MLX
import MLXNN
import ArsenalWire
import AVFoundation

/// RelayVSR: streaming 4× video super-resolution. Wan2.2-TI2V-5B (one step) makes a reference latent for every
/// `keyframe_interval`-th frame; the 31.9M Flash decoder enlarges every frame from the two surrounding references and
/// the low-resolution frame. The whole clip is one stream with one seed.
final class RelayVSRAdapter: NativeModel {
    let architecture = "relayvsr"
    let operations: Set<String> = ["upscale_video"]
    private(set) var pipeline: RelayVSRPipeline?
    var peakBytes: Int { Memory.peakMemory }
    var parameters: [String: MLXArray] {
        guard let pipeline else { return [:] }
        var result: [String: MLXArray] = [:]
        for (prefix, module) in [("wan.", pipeline.wan as Module), ("flash.", pipeline.flash)] {
            for (name, value) in module.parameters().flattened() { result[prefix + name] = value }
        }
        return result
    }
    /// Get casts both files (Wan BF16, Flash FP32) to FP16 file by file; nothing is quantized.
    static let conversion = NativeConversion(recipe: "cast:restoration-relayvsr", eligible: { _, _ in false })
    /// Padded output pixels per frame: the same bound as FlashVSR (about 4.2 megapixels).
    static let maxOutputPixels = 2048 * 2048
    static let cacheLimit = 2 << 30

    func load(_ context: NativeLoadContext, cancellation: NativeCancellation) throws {
        try cancellation.check()
        guard ["fp16", "bf16"].contains(context.precision) else { throw MediaBridge.error("RelayVSR runs at FP16 or BF16 only.") }
        let half: DType = context.precision == "bf16" ? .bfloat16 : .float16
        if context.randomWeights {
            // Plumbing fixture: one-block Wan and Flash with the same graph and relay schedule.
            let wan = WanDiT(.tiny()), flash = FlashDecoder(.tiny())
            for module in [wan as Module, flash] { try NativeParameters.initializeRandom(module, half: half) }
            wan.prepare(prompt: MLXArray.zeros([1, 8, WanConfig.tiny().textDim], dtype: half))
            pipeline = RelayVSRPipeline(wan: wan, flash: flash)
        } else {
            do { pipeline = try RelayVSRWeights.load(directory: context.weights, dtype: half) } catch let e as RelayVSRError { throw MediaBridge.error(e.description) }
        }
        try cancellation.check()
    }

    /// Source frame → (LR size the model sees, output size, LR padded to the stride). Output is 4× the LR size; a
    /// smaller `scale` or `target_height` first reduces the source (PIL bicubic) to a quarter of the output.
    static func geometry(height: Int, width: Int, scale: Double, targetHeight: Int?) throws
        -> (lrHeight: Int, lrWidth: Int, height: Int, width: Int, paddedHeight: Int, paddedWidth: Int)
    {
        guard scale.isFinite, (1...4).contains(scale), height > 0, width > 0 else { throw MediaBridge.error("scale must be between 1 and 4.") }
        let wanted = Double(targetHeight ?? Int((Double(height) * scale).rounded()))
        guard wanted >= Double(height) - 0.5, wanted <= Double(height * 4) else {
            throw MediaBridge.error("RelayVSR enlarges from one to four times; target_height must be in that range.")
        }
        let lh = min(height, max(1, Int((wanted / 4).rounded())))
        let lw = lh == height ? width : min(width, max(1, Int((Double(width) * Double(lh) / Double(height)).rounded())))
        let s = RelayVSRStream.stride, ph = (lh + s - 1) / s * s, pw = (lw + s - 1) / s * s
        guard ph * pw * 16 <= maxOutputPixels else {
            throw MediaBridge.error("Output \(4 * lw)×\(4 * lh) exceeds RelayVSR's bound of about 4.2 megapixels per frame; lower scale or target_height.")
        }
        return (lh, lw, 4 * lh, 4 * lw, ph, pw)
    }

    /// Runs a stream step; the stream's own refusal (non-finite latents or frames) becomes a clear job failure.
    static func model<T>(_ body: () throws -> T) throws -> T {
        do { return try body() } catch let e as RelayVSRError { throw WorkerFailure(code: "invalid_model_output", message: e.description) }
    }

    /// (H, W, 3) RGB 0…255 → padded (1, ph, pw, 3) in [−1, 1], reducing first when the LR size is smaller.
    static func prepare(_ rgb: MLXArray, lrHeight: Int, lrWidth: Int, paddedHeight: Int, paddedWidth: Int, matrices: (y: MLXArray, x: MLXArray)?) -> MLXArray {
        var x = rgb
        if lrHeight != rgb.dim(0) || lrWidth != rgb.dim(1) { x = FlashVSRPreprocess.bicubic8(rgb, outH: lrHeight, outW: lrWidth, matrices: matrices) }
        x = x / 127.5 - 1
        if paddedHeight > lrHeight || paddedWidth > lrWidth {
            x = padded(x, widths: [.init((0, paddedHeight - lrHeight)), .init((0, paddedWidth - lrWidth)), 0], mode: .edge)
        }
        return x.expandedDimensions(axis: 0)
    }

    func run(_ operation: String, input: JSONObject, cancellation: NativeCancellation, emit: (WireFrame) throws -> Void) throws -> JSONObject {
        guard operation == "upscale_video", let pipeline else { throw MediaBridge.error("RelayVSR is not loaded or the operation is unsupported.") }
        let root = try MediaBridge.output(input), scale = input["scale"]?.number ?? 4
        let rawHeight = input["target_height"]?.number
        guard rawHeight == nil || (rawHeight!.isFinite && rawHeight!.rounded() == rawHeight && (2...8192).contains(rawHeight!)) else {
            throw MediaBridge.error("target_height must be an integer from 2 to 8192.")
        }
        let rawSeed = input["seed"]?.number ?? 0
        guard rawSeed.isFinite, rawSeed.rounded() == rawSeed, (0...Double(UInt32.max)).contains(rawSeed) else { throw MediaBridge.error("seed must be a uint32.") }
        let rawInterval = input["keyframe_interval"]?.number ?? 15
        guard rawInterval.isFinite, rawInterval.rounded() == rawInterval, (1...60).contains(rawInterval) else {
            throw MediaBridge.error("keyframe_interval must be an integer from 1 to 60.")
        }
        let source = try MediaBridge.path(input["video"]), reader = try MediaBridge.wait { try await NativeVideoReader(url: source) }
        defer { reader.cancel() }
        let previousCache = Memory.cacheLimit
        Memory.cacheLimit = Self.cacheLimit
        defer { Memory.cacheLimit = previousCache; Memory.clearCache() }
        let url = root.appendingPathComponent("upscaled.mp4"), expected = MediaBridge.frameEstimate(source)
        var writer: NativeVideoWriter?, done = false, written = 0, origin: Double?, times: [CMTime] = []
        var stream: RelayVSRStream?, size: (lrHeight: Int, lrWidth: Int, height: Int, width: Int, paddedHeight: Int, paddedWidth: Int)?
        var matrices: (y: MLXArray, x: MLXArray)?, sourceSize = (0, 0)
        defer { if !done { writer?.cancel(); try? FileManager.default.removeItem(at: url) } }
        try MediaBridge.begin(total: expected, label: "Upscaling", emit: emit)
        func write(_ frames: [MLXArray]) throws {
            guard let g = size else { return }
            for frame in frames {
                try cancellation.check()
                let image = clip((frame[0..., 0..<g.height, 0..<g.width] + 1) / 2, min: 0, max: 1)
                if writer == nil { writer = try NativeVideoWriter(url: url, width: g.width, height: g.height, transform: reader.transform) }
                try writer!.append(MediaBridge.buffer(image), time: times[written], cancellation: cancellation); written += 1
                try MediaBridge.progress(written, total: expected, label: "Upscaling", emit: emit)
            }
        }
        while let sample = try reader.next() {
            try cancellation.check()
            let timestamp = CMSampleBufferGetPresentationTimeStamp(sample).seconds
            if origin == nil { origin = timestamp }
            let frame = try FlashVSRAdapter.rgb255(sample)
            if size == nil {
                let g = try Self.geometry(height: frame.dim(0), width: frame.dim(1), scale: scale, targetHeight: rawHeight.map(Int.init))
                size = g; sourceSize = (frame.dim(0), frame.dim(1))
                if g.lrHeight != frame.dim(0) {
                    matrices = (FlashVSRPreprocess.bicubicMatrix(inN: frame.dim(0), outN: g.lrHeight), FlashVSRPreprocess.bicubicMatrix(inN: frame.dim(1), outN: g.lrWidth))
                }
                stream = RelayVSRStream(pipeline: pipeline, height: g.paddedHeight, width: g.paddedWidth, interval: Int(rawInterval), seed: UInt64(rawSeed)) {
                    try cancellation.check()
                }
            }
            guard let g = size, let stream, sourceSize == (frame.dim(0), frame.dim(1)) else { throw MediaBridge.error("Video frames change size.") }
            times.append(CMTime(seconds: timestamp - origin!, preferredTimescale: 60000))
            let lr = Self.prepare(frame, lrHeight: g.lrHeight, lrWidth: g.lrWidth, paddedHeight: g.paddedHeight, paddedWidth: g.paddedWidth, matrices: matrices)
            try write(Self.model { try stream.push(lr) })
        }
        guard let stream else { throw MediaBridge.error("Video has no frames.") }
        try write(Self.model { try stream.finish() })
        guard let writer, written == times.count else { throw MediaBridge.error("RelayVSR returned \(written) frames for \(times.count).") }
        try MediaBridge.wait { try await writer.finish() }; done = true
        do {
            try MediaBridge.keepAudio(from: source, video: url, origin: origin ?? 0, cancellation: cancellation)
        } catch {
            try? FileManager.default.removeItem(at: url); throw error
        }
        return ["files": [.object(try NativeMedia.file(url, root: root, mime: "video/mp4", id: "video"))]]
    }
    func unload() { pipeline = nil; Memory.clearCache() }
}
