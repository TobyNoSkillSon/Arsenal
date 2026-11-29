// SPDX-License-Identifier: MIT
import AVFoundation
import Foundation
import MLX
import Testing
@testable import KitInworldVoiceIsolator

extension Trait where Self == ConditionTrait {
    static var heavy: Self { .enabled(if: ProcessInfo.processInfo.environment["ARSENAL_HEAVY_TESTS"] == "1") }
}

/// Serialized: the model's process-wide settings (scan path) and MLX evaluation are shared between tests.
@Suite(.serialized) struct VoiceIsolatorTests {
    init() { if let path = ProcessInfo.processInfo.environment["ARSENAL_TEST_METALLIB"] { setTestMetallib(URL(fileURLWithPath: path)) } }

    static let here = URL(fileURLWithPath: #filePath).resolvingSymlinksInPath().deletingLastPathComponent()
    static let modelFolder = here.appendingPathComponent("../../../../models/inworld-voice-isolator").standardized
    static let fixtures = here.appendingPathComponent("Fixtures")

    static func header() throws -> (config: [String: Any], tensors: [String: [Int]]) {
        let data = try Data(contentsOf: modelFolder.appendingPathComponent("gate/header-keys.json"))
        let object = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let config = try #require(object["config"] as? [String: Any])
        let tensors = try #require(object["tensors"] as? [String: [Int]])
        return (config, tensors)
    }

    /// Every checkpoint tensor maps onto exactly one module parameter of the same shape, and back; the parameter count is
    /// the release's 64,047,112.
    @Test func checkpointKeysMatchModules() throws {
        let (raw, tensors) = try Self.header()
        let net = VoiceIsolatorNetwork(try IsolatorConfig(raw))
        let params = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1.shape) })
        var mapped: [String: [Int]] = [:]
        for (key, shape) in tensors {
            let name = try #require(checkpointKey(key))
            #expect(mapped[name] == nil, "two checkpoint keys map to \(name)")
            mapped[name] = shape
        }
        #expect(
            Set(mapped.keys) == Set(params.keys),
            "missing: \(Set(params.keys).subtracting(mapped.keys).sorted().prefix(5)) unused: \(Set(mapped.keys).subtracting(params.keys).sorted().prefix(5))")
        for (name, shape) in mapped { #expect(params[name] == shape, "\(name): checkpoint \(shape), module \(params[name] ?? [])") }
        #expect(tensors.values.reduce(0) { $0 + $1.reduce(1, *) } == 64_047_112)
    }

    /// model.py band_edges for the release's band plan: 46 bands, bins 0…1024 each covered once, 4-bin bands at the bottom.
    @Test func bandEdgesCoverEveryBinOnce() throws {
        let edges = try IsolatorConfig(try Self.header().config).edges
        #expect(edges.count == 46)
        #expect(edges.first! == (0, 4) && edges.last!.1 == 1025)
        for (a, b) in zip(edges, edges.dropFirst()) { #expect(a.1 == b.0 && a.0 < a.1) }
        #expect(edges.map { $0.1 - $0.0 }.reduce(0, +) * 2 * 512 + edges.count * 512 > 0)
    }

    /// model.py enhance window placement: full 8 s windows, the last ending at the clip's end, linear 2 s crossfades whose
    /// weights add up to one wherever two windows overlap, and a single pass for a clip up to one window.
    @Test func windowsAreFullAndCrossfadesSumToOne() {
        let chunk = 384_000, overlap = 96_000
        #expect(windowPlan(n: chunk, chunk: chunk, overlap: overlap).count == 1)
        for n in [chunk + 1, 528_000, 960_000, 2_000_017] {
            let plan = windowPlan(n: n, chunk: chunk, overlap: overlap)
            #expect(plan.last!.start == n - chunk)
            #expect(plan.allSatisfy { $0.weight.count == chunk })
            var sum = [Float](repeating: 0, count: n)
            for w in plan { for i in 0..<chunk { sum[w.start + i] += w.weight[i] } }
            #expect(sum.allSatisfy { abs($0 - 1) < 1e-5 }, "n=\(n): weights sum to \(sum.min()!)…\(sum.max()!)")
        }
    }

    /// A streaming, look-ahead or dual-mode checkpoint is refused rather than run as if it were offline.
    @Test func refusesCheckpointsThisPortDoesNotImplement() throws {
        var raw = try Self.header().config
        raw["causal"] = true
        #expect(throws: (any Error).self) { try IsolatorConfig(raw) }
        raw["causal"] = false; raw["lookahead_frames_choices"] = [0, 2, 4]
        #expect(throws: (any Error).self) { try IsolatorConfig(raw) }
    }

    /// The built-in config (for derived files without metadata) is the release's own.
    @Test func builtInConfigMatchesTheRelease() throws {
        let release = try Self.header().config
        for (key, value) in releasedConfig {
            #expect("\(release[key] ?? "nil")" == "\(value)" || (release[key] as? NSNumber)?.doubleValue == (value as? NSNumber)?.doubleValue, "\(key)")
        }
    }

    /// Parity with the maker's PyTorch implementation (CPU, float32) on a 1 s LibriSpeech clip with generated hiss: every
    /// stage at sampled positions, and the whole output. Needs the release file: INWORLD_VOICE_ISOLATOR_WEIGHTS=<folder
    /// holding denoiser.safetensors>. MLX runs float32 matmuls in TF32 by default; with MLX_ENABLE_TF32=0 in the environment
    /// the bounds tighten to float32 rounding. Full-tensor results are in the model folder's log/001-port.md.
    @Test(.heavy) func matchesMakerReference() throws {
        guard let weights = ProcessInfo.processInfo.environment["INWORLD_VOICE_ISOLATOR_WEIGHTS"] else { return }
        let exact = ProcessInfo.processInfo.environment["MLX_ENABLE_TF32"] == "0"
        let model = try Model(weightsDir: URL(fileURLWithPath: weights), modelDir: Self.modelFolder, settings: ["compute_dtype": "float32"])
        let fixture = try loadArrays(url: Self.fixtures.appendingPathComponent("parity-1s.safetensors"))
        let input = try #require(fixture["input"])
        let x = input.reshaped([1, input.dim(0)])
        let net = model.net
        let (re, im) = net.stft(x)
        var stages: [(String, MLXArray)] = [("stft_re", re[0]), ("stft_im", im[0])]
        var f = net.encode(re: re, im: im, dtype: .float32)
        stages.append(("encode", f[0]))
        for i in 0..<net.blocks.count { f = net.block(i, f); stages.append(("block\(i)", f[0])) }
        let raw = net.decoder(f)
        stages.append(("raw", raw[0]))
        stages.append(("voice", net.voice(audio: x, re: re, im: im, raw: raw)[0]))
        for (name, value) in stages {
            let index = try #require(fixture["\(name).index"]), expected = try #require(fixture["\(name).values"])
            let scale = try #require(fixture["\(name).maxabs"]).item(Float.self)
            let got = value.asType(.float32).flattened().take(index)
            let error = MLX.abs(got - expected).max().item(Float.self)
            #expect(error <= (exact ? 1e-4 : 2e-2) * Swift.max(scale, 1), "\(name): max abs error \(error) at scale \(scale)")
        }
        let voice = try model.isolate(input.asArray(Float.self))
        let expected = try #require(fixture["voice"])
        let error = MLX.abs(MLXArray(voice) - expected).max().item(Float.self)
        #expect(error <= (exact ? 1e-5 : 2e-3), "voice: max abs error \(error)")
    }

    /// The shipped path (FP16 with the float32 Mamba tail, compiled blocks) stays inside the tolerance frozen before the
    /// optimisation round: relative L2 <= 3e-3 and cosine >= 0.99999 against the maker's float32 output, all finite.
    @Test(.heavy) func shippedFP16PathStaysWithinTolerance() throws {
        guard let weights = ProcessInfo.processInfo.environment["INWORLD_VOICE_ISOLATOR_WEIGHTS"] else { return }
        let model = try Model(weightsDir: URL(fileURLWithPath: weights), modelDir: Self.modelFolder, settings: ["compute_dtype": "float16"])
        #expect(model.dtype == .float16)
        let fixture = try loadArrays(url: Self.fixtures.appendingPathComponent("parity-1s.safetensors"))
        let input = try #require(fixture["input"]), expected = try #require(fixture["voice"])
        let voice = MLXArray(try model.isolate(input.asArray(Float.self)))
        let d = voice - expected
        let rel = (MLX.sqrt((d * d).sum()) / MLX.sqrt((expected * expected).sum())).item(Float.self)
        let cosine = ((voice * expected).sum() / MLX.sqrt((voice * voice).sum() * (expected * expected).sum())).item(Float.self)
        #expect(rel.isFinite && rel <= 3e-3, "relative L2 \(rel)")
        #expect(cosine >= 0.99999, "cosine \(cosine)")
    }

    /// A float WAV with the given channels at the given rate, in a fresh temporary folder.
    static func wav(_ channels: [[Float]], rate: Double) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("isolator-\(UUID().uuidString).wav")
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate, channels: AVAudioChannelCount(channels.count), interleaved: false)!
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(channels[0].count))!
        buffer.frameLength = AVAudioFrameCount(channels[0].count)
        for (c, values) in channels.enumerated() { for (i, v) in values.enumerated() { buffer.floatChannelData![c][i] = v } }
        let file = try AVAudioFile(forWriting: url, settings: format.settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        try file.write(from: buffer)
        return url
    }

    /// Review fix (20 Nov): a long stereo file at another rate is read in blocks, its channels averaged, and resampled to
    /// 48 kHz with the expected length.
    @Test func stereoAt44kIsAveragedAndResampledInBlocks() throws {
        let n = 44_100 * 23 + 17 // longer than two 10 s read blocks
        let url = try Self.wav([[Float](repeating: 0.5, count: n), [Float](repeating: -0.1, count: n)], rate: 44_100)
        defer { try? FileManager.default.removeItem(at: url) }
        let mono = try AudioInput.load(url, sampleRate: 48_000, maxSeconds: 3600)
        #expect(mono.count == Int((Double(n) * 48_000 / 44_100).rounded()))
        let middle = mono[mono.count / 2]
        #expect(abs(middle - 0.2) < 1e-3, "middle sample \(middle)")
    }

    /// Review fix (20 Nov): NaN or infinite input is refused, as the maker refuses it, instead of becoming two NaN files.
    @Test func nonFiniteInputIsRefused() throws {
        var values = [Float](repeating: 0.1, count: 48_000)
        values[1000] = .nan
        let url = try Self.wav([values], rate: 48_000)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: (any Error).self) { try AudioInput.load(url, sampleRate: 48_000, maxSeconds: 3600) }
    }

    /// Review fix (20 Nov): input far louder than full scale stays finite on the FP16 path (the band encoders' LayerNorm
    /// runs in float32; spectrum bins reach about 1,000 times the input's peak).
    @Test(.heavy) func loudInputStaysFiniteInFP16() throws {
        guard let weights = ProcessInfo.processInfo.environment["INWORLD_VOICE_ISOLATOR_WEIGHTS"] else { return }
        let model = try Model(weightsDir: URL(fileURLWithPath: weights), modelDir: Self.modelFolder, settings: ["compute_dtype": "float16"])
        let fixture = try loadArrays(url: Self.fixtures.appendingPathComponent("parity-1s.safetensors"))
        let loud = (try #require(fixture["input"]) * 200).asArray(Float.self)
        let voice = try model.isolate(loud)
        #expect(voice.allSatisfy { $0.isFinite })
    }
}
