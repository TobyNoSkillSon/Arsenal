// SPDX-License-Identifier: MIT
import CoreGraphics
import ImageIO
import Foundation
import ArsenalWire
import IntegrationKit
import LTXVideo
import MLX

/// LTX-2.5 Fast (distilled), int8: text-to-video and image-to-video with a synchronized 48 kHz stereo soundtrack.
///
/// The folder's weights are the mlx-community int8 pack (text encoder, connector, VAEs, upsampler, audio VAE, vocoder);
/// the int8 distilled transformer is the `transformer` asset. One request runs the pipeline's own two stages (8 steps
/// at half size from the pipeline's standard noise, a 2x latent upscale, 3 refine steps), then decodes video and sound.
final class LTXAdapter: NativeModel {
    let architecture = "ltx2.5"
    let operations: Set<String> = ["generate_video", "image_to_video"]
    private var pipeline: LTX2Pipeline?
    var peakBytes: Int { Memory.peakMemory }
    var parameters: [String: MLXArray] { pipeline?.residentParameters ?? [:] }

    static let transformerFile = "transformer-distilled.safetensors"

    /// The transformer checkpoint: the `transformer` asset (Get) or, for a hand-assembled folder, beside the pack.
    static func transformerPath(weights: URL, assets: [String: URL]) throws -> URL {
        let candidates = [assets["transformer"]?.appendingPathComponent(transformerFile), weights.appendingPathComponent(transformerFile)].compactMap { $0 }
        guard let found = candidates.first(where: { FileManager.default.fileExists(atPath: $0.path) }) else {
            throw WorkerFailure(code: "invalid_request", message: "The LTX-2.5 transformer (\(transformerFile)) is missing from the transformer asset.")
        }
        return found
    }

    func load(_ context: NativeLoadContext, cancellation: NativeCancellation) throws {
        try cancellation.check()
        guard context.precision == "int8" else {
            throw WorkerFailure(code: "invalid_request", message: "LTX-2.5 Fast runs the int8 release only.")
        }
        guard !context.randomWeights else {
            throw WorkerFailure(code: "invalid_request", message: "LTX-2.5 Fast has no random-weight fixture; its tests check requests, geometry and the MP4 writer.")
        }
        let weights = context.weights
        guard LTX2Pipeline.isLTX25(ltxDir: weights) else {
            throw WorkerFailure(code: "invalid_request", message: "The LTX-2.5 pack (gemma4-12b-ltx-v1/) is missing from the weights.")
        }
        let transformer = try Self.transformerPath(weights: weights, assets: context.assets)
        pipeline = try VideoRuntime.wait(cancellation: cancellation) {
            try await LTX2Pipeline.load(ltxDir: weights, gemmaDir: LTX2Pipeline.gemma4Dir(ltxDir: weights), transformerPath: transformer)
        }
        // Stages run one at a time: the transformer drops before the text encoder and the decoders load and comes back
        // from the page cache for denoising. Peak 23.8 GB instead of 34.8 GB at 512x896, same clip, no slower
        // (log/001-port.md).
        pipeline?.evictDiTBeforeDecode = true
        guard pipeline?.supportsTwoStage == true else {
            pipeline = nil
            throw WorkerFailure(code: "invalid_request", message: "The LTX-2.5 pack needs vae_encoder and spatial_upscaler_x2_v1_1 for its two-stage run.")
        }
    }

    func run(_ operation: String, input: JSONObject, cancellation: NativeCancellation, emit: (WireFrame) throws -> Void) throws -> JSONObject {
        guard let pipeline else { throw WorkerFailure(code: "invalid_request", message: "LTX-2.5 Fast is not loaded.") }
        let request = try VideoRequest.parse(operation, input)
        guard let outDir = input["out_dir"]?.string else { throw VideoRequest.failure("The host must supply out_dir.") }
        let root = URL(fileURLWithPath: outDir)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let initImage: CGImage? = try request.image.map { try VideoFrames.upright($0) }
        let started = Date()
        try emit(.json(VideoProgress.event(.init(phase: .encode))))
        let output = try VideoRuntime.wait(
            cancellation: cancellation, progress: { event in try emit(.json(VideoProgress.event(event))) },
            body: {
                try await pipeline.t2vTwoStage(
                    prompt: request.prompt, height: request.height, width: request.width, numFrames: request.frames, fps: request.fps,
                    seed: request.seed,
                    initImage: initImage.map { image in { width, height in try VideoFrames.initFrame(image, width: width, height: height) } })
            })
        try cancellation.check()
        let url = root.appendingPathComponent(operation == "image_to_video" ? "animated.mp4" : "video.mp4")
        try VideoFrames.write(output, to: url, fps: request.fps, cancellation: cancellation)
        var file = try NativeMedia.file(url, root: root, mime: "video/mp4", id: "video")
        file["width"] = .number(Double(request.width)); file["height"] = .number(Double(request.height))
        return [
            "files": [.object(file)], "seed": .number(Double(request.seed)), "frames": .number(Double(request.frames)),
            "fps": .number(request.fps), "seconds": .number((Date().timeIntervalSince(started) * 10).rounded() / 10)
        ]
    }

    func unload() { pipeline = nil; Memory.clearCache() }
}

/// Generation phases as the service reads progress (Activity, tool windows, job records).
enum VideoProgress {
    static func event(_ event: LTX2Progress.Event) -> JSONObject {
        let labels: [LTX2Progress.Phase: String] = [.encode: "Reading the prompt", .denoise: "Generating", .upsample: "Upscaling", .decode: "Decoding"]
        var result: JSONObject = ["event": "progress", "label": .string(labels[event.phase] ?? event.phase.rawValue), "phase": .string(event.phase.rawValue)]
        if let step = event.step { result["step"] = .number(Double(step)) }
        if let total = event.totalSteps { result["total"] = .number(Double(total)) }
        if let stage = event.stage, let stages = event.totalStages { result["stage"] = .number(Double(stage)); result["stages"] = .number(Double(stages)) }
        return result
    }
}

/// NativeModel runs on a serial queue; the pipeline is async. Runs `body` in a task, relays its progress events on the
/// calling thread (emit is not thread-safe) and turns the host's Cancel into task cancellation, which the pipeline
/// checks between Gemma layers, denoising steps, decode chunks and stages (a full-size step can outlast the host's
/// two-second grace, in which case the host ends the worker).
enum VideoRuntime {
    /// Progress and the result cross from the task to the waiting thread under one lock.
    private final class Exchange<T>: @unchecked Sendable {
        let lock = NSLock()
        var result: Result<T, Error>?
        var pending: [LTX2Progress.Event] = []
        func push(_ event: LTX2Progress.Event) { lock.withLock { pending.append(event) } }
        func drain() -> [LTX2Progress.Event] {
            lock.withLock {
                defer { pending = [] }; return pending
            }
        }
        func finish(_ value: Result<T, Error>) { lock.withLock { result = value } }
        func outcome() -> Result<T, Error>? { lock.withLock { result } }
    }

    static func wait<T>(
        cancellation: NativeCancellation, progress: (LTX2Progress.Event) throws -> Void = { _ in },
        body: @escaping @Sendable () async throws -> T
    ) throws -> T {
        let done = DispatchSemaphore(value: 0)
        let exchange = Exchange<T>()
        let sink: LTX2Progress.Sink = { event in exchange.push(event) }
        let task = Task {
            let value: Result<T, Error>
            do { value = .success(try await LTX2Progress.$sink.withValue(sink) { try await body() }) } catch { value = .failure(error) }
            exchange.finish(value)
            done.signal()
        }
        var cancelled = false
        while done.wait(timeout: .now() + 0.25) == .timedOut {
            if !cancelled, (try? cancellation.check()) == nil { cancelled = true; task.cancel() }
            for event in exchange.drain() { try? progress(event) }
        }
        for event in exchange.drain() { try? progress(event) }
        if cancelled { throw WorkerFailure(code: "cancelled", message: "Request cancelled.") }
        return try exchange.outcome()!.get()
    }
}

enum VideoFrames {
    /// The image as it is meant to be seen: EXIF orientation applied (a portrait iPhone photo stays portrait), at most
    /// 4096 pixels on the long side. NativeMedia.image bounds and validates it first.
    static func upright(_ url: URL) throws -> CGImage {
        let checked = try NativeMedia.image(url)
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
            let image = CGImageSourceCreateThumbnailAtIndex(
                source, 0,
                [
                    kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                    kCGImageSourceThumbnailMaxPixelSize: min(4096, max(checked.width, checked.height)), kCGImageSourceShouldCache: false
                ] as CFDictionary)
        else { throw VideoRequest.failure("Could not read the image.") }
        return image
    }

    /// A still for first-frame conditioning: aspect-fill centre crop to (width, height), (1, 3, 1, H, W) bf16 in [-1, 1].
    static func initFrame(_ image: CGImage, width: Int, height: Int) throws -> MLXArray {
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let drawn = rgba.withUnsafeMutableBytes { raw -> Bool in
            guard
                let context = CGContext(
                    data: raw.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                    space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
            else { return false }
            let scale = max(CGFloat(width) / CGFloat(image.width), CGFloat(height) / CGFloat(image.height))
            let w = CGFloat(image.width) * scale, h = CGFloat(image.height) * scale
            context.interpolationQuality = .high
            // Drawing into a bitmap context already gives top-row-first rows (no flip; upstream fixed an inverted frame 0).
            context.draw(image, in: CGRect(x: (CGFloat(width) - w) / 2, y: (CGFloat(height) - h) / 2, width: w, height: h))
            return true
        }
        guard drawn else { throw VideoRequest.failure("Could not prepare the image.") }
        let hwc = MLXArray(rgba, [height, width, 4])[.ellipsis, 0..<3].asType(.float32) / 127.5 - 1
        return hwc.transposed(2, 0, 1).expandedDimensions(axis: 0).expandedDimensions(axis: 2).asType(.bfloat16)
    }

    /// Pipeline output (video (1,3,F,H,W) in [-1,1], audio (1,2,T) at 48 kHz) → H.264 + AAC MP4, eight frames at a time.
    static func write(_ output: LTX2Pipeline.Output, to url: URL, fps: Double, cancellation: NativeCancellation) throws {
        let video = output.video
        guard video.ndim == 5, video.dim(1) == 3, video.dim(2) > 0 else { throw VideoRequest.failure("The pipeline returned no frames.") }
        try? FileManager.default.removeItem(at: url)
        let writer = try MP4StreamWriter(url: url, width: video.dim(4), height: video.dim(3), fps: fps, expectAudio: output.audio != nil)
        var finished = false
        defer { if !finished { writer.cancel(); try? FileManager.default.removeItem(at: url) } }
        try writer.attachAudio(output.audio)
        let frames = video.dim(2)
        for start in stride(from: 0, to: frames, by: 8) {
            try cancellation.check()
            let chunk = video[0..., 0..., start..<min(start + 8, frames)].transposed(0, 2, 3, 4, 1)
            try writer.appendSync(framesChunk: chunk, totalFrames: frames)
        }
        try VideoRuntime.wait(cancellation: cancellation) { try await writer.finish() }
        finished = true
    }
}
