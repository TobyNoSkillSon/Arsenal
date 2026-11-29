// SPDX-License-Identifier: MIT
// Inworld Voice Isolator v1 (offline): one audio or video file in, the isolated voice and the removed background out, as
// the maker's `voice-isolate` command writes them (float32 WAV at 48 kHz; background = input - voice). The network is in
// VoiceIsolator.swift; this file is the request path: decoding, the maker's 8 s windows with 2 s linear crossfades
// (model.py enhance), batched through the network, and the two files.
import AVFoundation
import Foundation
import MLX
import MLXNN

/// The kind in model.toml.
let modelKind = "audio"
/// The [[op]] names in model.toml.
let modelOps = ["separate_audio"]

private struct Stem { let id: String, label: String, aliases: [String] }

/// The released checkpoint's architecture (denoiser.safetensors metadata "config" at 9b0285b), used when a derived
/// half-precision file no longer carries the metadata.
let releasedConfig: [String: Any] = [
    "band_plan": [[100, 1000], [250, 4000], [500, 8000], [1000, 16000], [2000, 24000]],
    "block_types": ["transformer", "mamba", "transformer", "mamba", "transformer", "mamba", "transformer"],
    "causal": false, "chunk_seconds": 8.0, "correction_bound": 0.5, "dual_mode": false, "exclusive_axes": "time",
    "exclusive_self_attention": true, "hop_length": 480, "lookahead_frames": 0, "lookahead_frames_choices": [Int](),
    "mamba_conv": 4, "mamba_expand": 2, "mamba_state": 16, "mode_film": false, "n_fft": 2048, "num_heads": 8,
    "overlap_seconds": 2.0, "sample_rate": 48000, "width": 512,
]

final class Model {
    let net: VoiceIsolatorNetwork
    /// The dtype the network computes in: the stored weights' (float32 for the original release file in the lab).
    let dtype: DType
    /// Windows run through the network together. Default 1: on the M5 Max, 4 or 9 windows per call were 25 % slower
    /// and multiplied peak memory (log/002-speed.md).
    let batch: Int
    static let maxSeconds: Double = 3600
    private let stems = [
        Stem(id: "voice", label: "Voice", aliases: ["voice", "vocals", "speech", "dialog", "dialogue", "clean", "foreground"]),
        Stem(id: "background", label: "Background", aliases: ["background", "noise", "rest", "other", "residual", "accompaniment"]),
    ]

    init(weightsDir: URL, modelDir: URL, settings: [String: Any]) throws {
        Memory.cacheLimit = 1 << 30
        let files = try FileManager.default.contentsOfDirectory(at: weightsDir, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }.sorted { $0.path < $1.path }
        guard let file = files.first else { throw RunnerError.failed("No .safetensors file in \(weightsDir.path).") }
        let (arrays, metadata) = try loadArraysAndMetadata(url: file)
        var raw = releasedConfig
        if let text = metadata["config"], let parsed = try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any] {
            raw = parsed
        }
        let config = try IsolatorConfig(raw)
        // The stored precision: FP16 when any tensor is FP16 (a half cast keeps a too-large tensor in float32).
        let floats = arrays.values.map(\.dtype).filter(\.isFloatingPoint)
        let stored: DType = floats.contains(.float16) ? .float16 : floats.contains(.bfloat16) ? .bfloat16 : (floats.first ?? .float16)
        // Settings may ask for another compute dtype (lab experiments); the default is the stored weights' own.
        switch settings["compute_dtype"] as? String {
        case "float32": dtype = .float32
        case "float16": dtype = .float16
        case "bfloat16": dtype = .bfloat16
        default: dtype = stored
        }
        batch = 1
        net = VoiceIsolatorNetwork(config)
        var weights: [String: MLXArray] = [:]
        for (key, value) in arrays {
            // Training-side extras the maker's loader also drops.
            if key.hasPrefix("enhance_decoder.") || key.hasPrefix("decision_head.") { continue }
            weights[key] = value.dtype.isFloatingPoint ? value.asType(dtype) : value
        }
        try Weights.apply(weights, to: net, rename: checkpointKey)
        // The band encoders and decoder heads as batched matmuls over runs of equal-width bands (the same arithmetic).
        if (settings["grouped_bands"] as? Bool) ?? true { net.grouped = GroupedBands(net, dtype: dtype) }
        // The Metal scan, checked against the stock MLX scan once per process; the stock scan takes over if they disagree.
        // The seven blocks as one compiled graph: +24 % on the M5 Max at FP16, same output (log/002-speed.md).
        if (settings["compile"] as? Bool) ?? true { net.compileBlocks() }
        ScanSelfTest.run()
    }

    func run(op: String, params: Params) throws -> [String: Any] {
        guard op == "separate_audio" else { throw RunnerError.invalid("Unknown op \(op).") }
        let url = try params.file("audio")
        let wanted = try chosenStems(params)
        let rate = net.config.sampleRate
        let samples = try AudioInput.load(url, sampleRate: rate, maxSeconds: Model.maxSeconds)
        guard samples.count > 0 else { throw RunnerError.invalid("\(url.lastPathComponent) holds no audio.") }
        let voice = try isolate(samples, cancelled: params.checkCancelled)
        guard voice.allSatisfy({ $0.isFinite }) else { throw RunnerError.failed("The isolated voice is not finite; nothing was written.") }
        let dir = try outputDirectory(params)
        var files: [[String: Any]] = []
        for (order, stem) in wanted.enumerated() {
            let track: [Float]
            if stem.id == "voice" {
                track = voice
            } else {
                track = zip(samples, voice).map { $0 - $1 }
            }
            let out = dir.appendingPathComponent("\(stem.id).wav")
            try AudioOutput.writeFloatWAV(track, sampleRate: rate, to: out)
            files.append([
                "id": stem.id, "path": out.path, "name": "\(stem.id).wav", "mime": "audio/wav", "label": stem.label, "order": order,
                "bytes": try Files.size(out), "sha256": try Files.sha256(out),
            ])
        }
        return ["files": files]
    }

    /// model.py enhance over mono 48 kHz samples: one pass for a clip up to one window, else full 8 s windows that
    /// overlap by 2 s with linear crossfades, `batch` windows per network call.
    func isolate(_ samples: [Float], cancelled: () throws -> Void = {}) throws -> [Float] {
        let c = net.config
        let chunk = Int(c.chunkSeconds * Double(c.sampleRate))
        let overlap = Swift.min(Int(c.overlapSeconds * Double(c.sampleRate)), chunk / 2)
        let n = samples.count
        if n <= chunk {
            let y = net(MLXArray(samples).reshaped([1, n]), dtype: dtype)
            return y[0].asType(.float32).asArray(Float.self)
        }
        let plan = WindowPlan(n: n, chunk: chunk, overlap: overlap)
        var out = [Float](repeating: 0, count: n)
        var index = 0
        try samples.withUnsafeBufferPointer { source in
            while index < plan.starts.count {
                try cancelled()
                let group = Array(index..<Swift.min(index + batch, plan.starts.count))
                let x = MLXArray(group.flatMap { Array(source[plan.starts[$0]..<(plan.starts[$0] + chunk)]) }, [group.count, chunk])
                let y = net(x, dtype: dtype).asType(.float32)
                eval(y)
                let values = y.asArray(Float.self)
                for (g, k) in group.enumerated() {
                    let base = g * chunk, start = plan.starts[k]
                    for i in 0..<chunk { out[start + i] += values[base + i] * plan.weight(k, i) }
                }
                Memory.clearCache()
                index += batch
            }
        }
        // The crossfades sum to one everywhere (the maker divides by their sum, clamped at 1e-6).
        return out
    }

    /// `stems` picks outputs (default both); `mode: remove` returns the stems not listed.
    private func chosenStems(_ params: Params) throws -> [Stem] {
        let mode = params.string("mode", default: "extract")
        guard mode == "extract" || mode == "remove" else { throw RunnerError.invalid("mode must be extract or remove.") }
        guard params.raw["stems"] != nil else {
            if mode == "remove" { throw RunnerError.invalid("mode remove needs stems: the stems to leave out.") }
            return stems
        }
        let names = try params.strings("stems").map { $0.lowercased().trimmingCharacters(in: .whitespaces) }
        var picked: [Stem] = []
        for name in names {
            guard let stem = stems.first(where: { $0.aliases.contains(name) }) else {
                throw RunnerError.invalid("Unknown stem \(name). This model returns voice and background.")
            }
            if !picked.contains(where: { $0.id == stem.id }) { picked.append(stem) }
        }
        if mode == "remove" {
            let rest = stems.filter { s in !picked.contains { $0.id == s.id } }
            guard !rest.isEmpty else { throw RunnerError.invalid("Removing both stems leaves nothing to return.") }
            return rest
        }
        return picked
    }
}

// MARK: - Files

/// Arsenal passes `out_dir`; outside Arsenal, a new folder under $ARSENAL_SUPPORT_DIR/jobs (or the temporary folder).
private func outputDirectory(_ params: Params) throws -> URL {
    let dir: URL
    if let given = params.raw["out_dir"] as? String, !given.isEmpty {
        dir = URL(fileURLWithPath: given)
    } else {
        let support = ProcessInfo.processInfo.environment["ARSENAL_SUPPORT_DIR"] ?? NSTemporaryDirectory()
        dir = URL(fileURLWithPath: support).appendingPathComponent("jobs").appendingPathComponent(UUID().uuidString)
    }
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    return dir
}

enum AudioInput {
    /// Any audio file, or the first audio track of a video, as mono float32 at `sampleRate`: the channels are averaged
    /// (the maker's to_mono), then resampled with Core Audio's best-quality converter when the rate differs.
    static func load(_ url: URL, sampleRate: Int, maxSeconds: Double) throws -> [Float] {
        let (mono, rate) = try decode(url, maxSeconds: maxSeconds)
        guard !mono.isEmpty else { return [] }
        guard mono.allSatisfy({ $0.isFinite }) else { throw RunnerError.invalid("\(url.lastPathComponent) contains NaN or infinite samples.") }
        guard abs(rate - Double(sampleRate)) > 0.5 else { return mono }
        return try resample(mono, from: rate, to: Double(sampleRate))
    }

    private static func decode(_ url: URL, maxSeconds: Double) throws -> ([Float], Double) {
        if let file = try? AVAudioFile(forReading: url), file.length > 0 {
            let format = file.processingFormat
            guard Double(file.length) / format.sampleRate <= maxSeconds + 1 else { throw tooLong(Double(file.length) / format.sampleRate) }
            // Read in blocks of about 10 s, averaging channels as it goes, so a long multichannel file never sits whole in memory.
            let block = AVAudioFrameCount(Swift.max(1, Int(format.sampleRate * 10)))
            guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: block), let data = buffer.floatChannelData else {
                throw RunnerError.failed("Out of memory.")
            }
            let channels = Int(format.channelCount)
            var mono: [Float] = []
            mono.reserveCapacity(Int(file.length))
            while file.framePosition < file.length {
                try file.read(into: buffer, frameCount: block)
                let frames = Int(buffer.frameLength)
                if frames == 0 { break }
                if format.isInterleaved {
                    let p = data[0]
                    for i in 0..<frames { var s: Float = 0; for c in 0..<channels { s += p[i * channels + c] }; mono.append(s / Float(channels)) }
                } else {
                    for i in 0..<frames { var s: Float = 0; for c in 0..<channels { s += data[c][i] }; mono.append(s / Float(channels)) }
                }
            }
            return (mono, format.sampleRate)
        }
        return try decodeAsset(url, maxSeconds: maxSeconds)
    }

    /// Video files and containers AVAudioFile cannot open: the first audio track through AVAssetReader as float PCM at
    /// its own rate and channel count.
    private static func decodeAsset(_ url: URL, maxSeconds: Double) throws -> ([Float], Double) {
        let asset = AVURLAsset(url: url)
        let semaphore = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var loaded: (AVAssetTrack?, Double)? = nil
        Task {
            let track = try? await asset.loadTracks(withMediaType: .audio).first
            let seconds = (try? await asset.load(.duration))?.seconds ?? 0
            loaded = (track, seconds); semaphore.signal()
        }
        semaphore.wait()
        guard let (maybeTrack, reported) = loaded, let track = maybeTrack else {
            throw RunnerError.invalid("\(url.lastPathComponent) is not a readable audio or video file with sound.")
        }
        // An indefinite duration is unknown here; the decoded length is checked below.
        if reported.isFinite && reported > maxSeconds + 1 { throw tooLong(reported) }
        let reader: AVAssetReader
        do { reader = try AVAssetReader(asset: asset) } catch { throw RunnerError.invalid("\(url.lastPathComponent) cannot be read.") }
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM, AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false,
        ]
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
        reader.add(output)
        guard reader.startReading() else { throw RunnerError.invalid("\(url.lastPathComponent) cannot be decoded.") }
        var mono: [Float] = []
        var rate = 48000.0
        while let sample = output.copyNextSampleBuffer() {
            guard let description = CMSampleBufferGetFormatDescription(sample),
                let asbd = CMAudioFormatDescriptionGetStreamBasicDescription(description)?.pointee,
                let block = CMSampleBufferGetDataBuffer(sample)
            else { continue }
            rate = asbd.mSampleRate
            let channels = Int(Swift.max(asbd.mChannelsPerFrame, 1))
            // Copied out (a block buffer need not be contiguous).
            let length = CMBlockBufferGetDataLength(block)
            let count = length / 4 / channels
            guard count > 0 else { continue }
            var frame = [Float](repeating: 0, count: count * channels)
            guard frame.withUnsafeMutableBytes({ CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: count * channels * 4, destination: $0.baseAddress!) }) == noErr
            else { continue }
            for i in 0..<count {
                var s: Float = 0
                for c in 0..<channels { s += frame[i * channels + c] }
                mono.append(s / Float(channels))
            }
            if Double(mono.count) / rate > maxSeconds + 1 { throw tooLong(Double(mono.count) / rate) }
        }
        if reader.status == .failed { throw RunnerError.invalid("\(url.lastPathComponent) could not be decoded to the end.") }
        return (mono, rate)
    }

    static func resample(_ mono: [Float], from: Double, to: Double) throws -> [Float] {
        let inFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: from, channels: 1, interleaved: false)!
        let outFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: to, channels: 1, interleaved: false)!
        guard let converter = AVAudioConverter(from: inFormat, to: outFormat),
            let input = AVAudioPCMBuffer(pcmFormat: inFormat, frameCapacity: AVAudioFrameCount(mono.count))
        else { throw RunnerError.failed("Could not resample.") }
        converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue
        converter.sampleRateConverterAlgorithm = AVSampleRateConverterAlgorithm_Mastering
        input.frameLength = AVAudioFrameCount(mono.count)
        mono.withUnsafeBufferPointer { input.floatChannelData![0].update(from: $0.baseAddress!, count: mono.count) }
        let expected = Int((Double(mono.count) * to / from).rounded())
        guard let output = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: AVAudioFrameCount(expected + 4096)) else {
            throw RunnerError.failed("Out of memory.")
        }
        var fed = false
        var failure: NSError?
        converter.convert(to: output, error: &failure) { _, status in
            if fed { status.pointee = .endOfStream; return nil }
            fed = true; status.pointee = .haveData; return input
        }
        if let failure { throw RunnerError.failed(failure.localizedDescription) }
        var out = Array(UnsafeBufferPointer(start: output.floatChannelData![0], count: Int(output.frameLength)))
        if out.count > expected { out.removeLast(out.count - expected) } else if out.count < expected { out += [Float](repeating: 0, count: expected - out.count) }
        return out
    }

    private static func tooLong(_ seconds: Double) -> RunnerError {
        RunnerError.invalid("The audio is \(seconds.isFinite ? "\(Int(seconds)) s" : "too long"); at most \(Int(Model.maxSeconds)) s can be cleaned in one request.")
    }
}

enum AudioOutput {
    /// Mono 32-bit float WAV, unclipped: the maker writes voice/background pairs as float so their levels survive.
    static func writeFloatWAV(_ values: [Float], sampleRate: Int, to url: URL) throws {
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: Double(sampleRate), AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsBigEndianKey: false,
        ]
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate), channels: 1, interleaved: false)!
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(Swift.max(values.count, 1))) else {
            throw RunnerError.failed("Out of memory.")
        }
        buffer.frameLength = AVAudioFrameCount(values.count)
        values.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!, count: values.count) }
        do {
            let file = try AVAudioFile(forWriting: url, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
            try file.write(from: buffer)
        } catch { throw RunnerError.failed("Could not write \(url.lastPathComponent): \(error.localizedDescription)") }
    }
}
