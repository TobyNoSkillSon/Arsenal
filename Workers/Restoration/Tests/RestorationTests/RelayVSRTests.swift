// SPDX-License-Identifier: MIT
import Foundation
@testable import RestorationWorker
import Testing
import IntegrationKit
import ArsenalWire
import MLX
import MLXNN
import MLXRandom
@testable import RelayVSRNative

struct RelayVSRTests {
    static let modelFolder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../../../models/relayvsr").standardized

    /// Every checkpoint tensor maps onto exactly one module parameter of the same (MLX-layout) shape, and back.
    @Test func checkpointKeysMatchModules() throws {
        let data = try Data(contentsOf: Self.modelFolder.appendingPathComponent("gate/header-keys.json"))
        let files = try #require((try JSONSerialization.jsonObject(with: data) as? [String: Any])?["files"] as? [String: Any])
        func tensors(_ name: String) throws -> [String: [Int]] {
            let t = try #require((files[name] as? [String: Any])?["tensors"] as? [String: [Any]])
            return t.mapValues { $0.dropFirst().compactMap { $0 as? Int } }
        }
        let wan = try tensors(RelayVSRWeights.wanFile), flash = try tensors(RelayVSRWeights.flashFile)
        #expect(wan.count == RelayVSRWeights.wanTensorCount && flash.count == RelayVSRWeights.flashTensorCount)
        func shapes(_ m: Module) -> [String: [Int]] { Dictionary(uniqueKeysWithValues: m.parameters().flattened().map { ($0.0, $0.1.shape) }) }
        #expect(wan["prompt_embeds"] == [1, 512, 4096])
        // Shapes only, on MLX's CPU device: nothing is evaluated.
        NativeRuntime.prepare()
        Device.withDefaultDevice(.cpu) {
            var wanMapped = [String: [Int]]()
            for (k, s) in wan where k != "prompt_embeds" { wanMapped[k] = RelayVSRWeights.mapWan(k, MLXArray.zeros(s)).shape }
            #expect(wanMapped == shapes(WanDiT()))
            var flashMapped = [String: [Int]]()
            for (k, s) in flash { if let v = RelayVSRWeights.mapFlash(k, MLXArray.zeros(s)) { flashMapped[k] = v.shape } }
            #expect(flashMapped == shapes(FlashDecoder()))
            #expect(flash.count - flashMapped.count == 2) // condition_rgb_projection weight and bias
        }
    }

    /// The tiled layout gives each query exactly the maker's window: Wan's clamped `mask_mod` and Flash's centred,
    /// truncated `local_attention_mask`, on grids where the window bites, covers, and does not divide the tile.
    @Test(arguments: [
        (24, 44, 22, 40, SpatialWindow.Mode.clamped), (13, 50, 22, 40, .clamped), (5, 7, 2, 3, .clamped),
        (48, 88, 48, 48, .centred), (30, 37, 24, 24, .centred), (9, 11, 4, 4, .centred)
    ])
    func windowLayoutIsTheMakersMask(h: Int, w: Int, wh: Int, ww: Int, mode: SpatialWindow.Mode) {
        let planes = [SpatialWindow(wh, ww, mode), SpatialWindow(max(2, wh / 2), max(2, ww / 2), mode)]
        let l = WindowLayout(height: h, width: w, planes: planes)
        let total = l.regionTokens.reduce(0, +)
        func expected(_ p: SpatialWindow, qy: Int, qx: Int, ky: Int, kx: Int) -> Bool {
            switch p.mode {
            case .clamped:
                let a = min(p.height, h), b = min(p.width, w)
                let top = min(max(qy - a / 2, 0), h - a), left = min(max(qx - b / 2, 0), w - b)
                return ky >= top && ky < top + a && kx >= left && kx < left + b
            case .centred:
                let dy = ky - qy, dx = kx - qx
                return dy >= -p.height / 2 && dy < p.height / 2 && dx >= -p.width / 2 && dx < p.width / 2
            }
        }
        var mismatches = 0
        for token in 0..<(h * w) {
            let pos = Int(l.inverse[token]), tile = pos / l.tileTokens, qy = token / w, qx = token % w
            #expect(Int(l.queryIndex[pos]) == token && l.valid[pos])
            var offset = 0
            for (p, plane) in planes.enumerated() {
                var seen = Set<Int>()
                for j in 0..<l.regionTokens[p] where l.mask[pos * total + offset + j] {
                    seen.insert(Int(l.keyIndex[p][tile * l.regionTokens[p] + j]))
                }
                let want = Set((0..<(h * w)).filter { expected(plane, qy: qy, qx: qx, ky: $0 / w, kx: $0 % w) })
                if seen != want { mismatches += 1 }
                offset += l.regionTokens[p]
            }
        }
        #expect(mismatches == 0)
    }

    @Test func geometryIsFourTimesTheModelInput() throws {
        let g = try RelayVSRAdapter.geometry(height: 360, width: 624, scale: 4, targetHeight: nil)
        #expect(g.lrHeight == 360 && g.lrWidth == 624 && g.height == 1440 && g.width == 2496 && g.paddedHeight == 360 && g.paddedWidth == 624)
        let t = try RelayVSRAdapter.geometry(height: 720, width: 1280, scale: 4, targetHeight: 1080)
        #expect(t.lrHeight == 270 && t.lrWidth == 480 && t.height == 1080 && t.paddedHeight == 272)
        let odd = try RelayVSRAdapter.geometry(height: 181, width: 243, scale: 4, targetHeight: nil)
        #expect(odd.paddedHeight == 184 && odd.paddedWidth == 248 && odd.height == 724)
        #expect(throws: WorkerFailure.self) { try RelayVSRAdapter.geometry(height: 480, width: 854, scale: 4, targetHeight: nil) }
        #expect(throws: WorkerFailure.self) { try RelayVSRAdapter.geometry(height: 480, width: 640, scale: 5, targetHeight: nil) }
        #expect(throws: WorkerFailure.self) { try RelayVSRAdapter.geometry(height: 480, width: 640, scale: 2, targetHeight: 240) }
        #expect(RelayVSRAdapter.conversion.recipe == "cast:restoration-relayvsr")
        #expect(!RelayVSRAdapter.conversion.eligible("blocks.0.attn1.to_q.weight", [3072, 3072]))
    }

    /// PyTorch's align_corners=False rules: every row sums to one; edges clamp (bilinear) or replicate taps (bicubic).
    @Test func resizeWeightsFollowPyTorch() {
        for inN in [1, 5, 16] {
            for m in [RelayVSRResize.bilinearWeights(inN: inN, scale: 4), RelayVSRResize.bicubicWeights(inN: inN, scale: 4)] {
                for o in 0..<(inN * 4) { #expect(abs(m[o * inN..<(o + 1) * inN].reduce(0, +) - 1) < 1e-6) }
            }
        }
        let b = RelayVSRResize.bilinearWeights(inN: 5, scale: 4)
        #expect(b[0] == 1) // source −0.375 clamps to 0
        #expect(abs(b[2 * 5 + 0] - 0.875) < 1e-6 && abs(b[2 * 5 + 1] - 0.125) < 1e-6) // source 0.125
        let c = RelayVSRResize.bicubicWeights(inN: 5, scale: 4)
        // Output 2 → source 0.125: taps −1, 0, 1, 2 at distances 1.125, 0.125, 0.875, 1.875 (tap −1 replicates 0).
        func k(_ x: Double) -> Double { let a = -0.75, x = abs(x); return x <= 1 ? ((a + 2) * x - (a + 3)) * x * x + 1 : ((a * x - 5 * a) * x + 8 * a) * x - 4 * a }
        #expect(abs(Double(c[2 * 5 + 0]) - (k(1.125) + k(0.125))) < 1e-6 && abs(Double(c[2 * 5 + 2]) - k(1.875)) < 1e-6)
    }

    /// End-to-end smoke of the default path: the adapter as the worker runs it (FP16 load, `upscale_video`, defaults).
    /// RELAYVSR_WEIGHTS: the pinned snapshot; RELAYVSR_SMOKE_VIDEO: a short clip; RELAYVSR_SMOKE_OUT: output folder.
    @Test(.heavy) func smokeUpscalesAClip() throws {
        let env = ProcessInfo.processInfo.environment
        guard let weights = env["RELAYVSR_WEIGHTS"], let video = env["RELAYVSR_SMOKE_VIDEO"], let out = env["RELAYVSR_SMOKE_OUT"] else { return }
        NativeRuntime.prepare()
        let adapter = RelayVSRAdapter()
        let folder = Self.modelFolder.path
        try adapter.load(try NativeLoadContext(["weights_dir": .string(weights), "model_dir": .string(folder), "dtype": "fp16"]), cancellation: NativeCancellation())
        // FP16 headroom: the largest |x| the Wan residual stream reaches on this clip (FP16 tops out at 65504).
        let wan = try #require(adapter.pipeline?.wan)
        wan.monitorResiduals = true
        let started = Date()
        let result = try adapter.run("upscale_video", input: ["video": .object(["path": .string(video)]), "out_dir": .string(out)], cancellation: NativeCancellation()) { _ in }
        let peak = try #require(wan.residualPeak).item(Float.self)
        print("RELAYVSR smoke seconds=\(Date().timeIntervalSince(started)) peak_bytes=\(adapter.peakBytes) wan_residual_peak=\(peak) result=\(result)")
        if let report = env["RELAYVSR_SMOKE_REPORT"] {
            let json = try JSONSerialization.data(withJSONObject: ["wan_residual_peak_abs": Double(peak), "peak_bytes": adapter.peakBytes], options: [.sortedKeys])
            try json.write(to: URL(fileURLWithPath: report))
        }
        #expect(result["files"]?.array?.count == 1)
        #expect(peak.isFinite && peak < 65504)
    }

    /// The stream's refusal of non-finite values reaches the host as a clear job failure, not a crash or garbage.
    @Test func nonFiniteRefusalBecomesAJobFailure() {
        #expect(throws: WorkerFailure.self) { try RelayVSRAdapter.model { () throws -> Int in throw RelayVSRError("non-finite") } }
        #expect((try? RelayVSRAdapter.model { 3 }) == 3)
    }

    static func tinyPipeline() throws -> RelayVSRPipeline {
        let wan = WanDiT(.tiny()), flash = FlashDecoder(.tiny())
        for module in [wan as Module, flash] { try NativeParameters.initializeRandom(module) }
        wan.prepare(prompt: MLXArray.zeros([1, 8, WanConfig.tiny().textDim], dtype: .float16))
        return RelayVSRPipeline(wan: wan, flash: flash)
    }

    static func tinyFrame(_ i: Int) -> MLXArray {
        MLXRandom.uniform(low: -1, high: 1, [1, 32, 40, 3], key: MLXRandom.key(UInt64(i))).asType(.float16)
    }

    /// Cancellation is checked before every frame decode inside a window: a cancel during the window's decode stops it
    /// there instead of after all 16 frames (tiny random weights).
    @Test(.heavy) func cancellationStopsInsideAWindow() throws {
        NativeRuntime.prepare()
        let pipeline = try Self.tinyPipeline()
        var checks = 0
        // Calls: keyframe 0, then frames pushed 1…15 make the window: keyframe 15, then one check per decode.
        let stream = RelayVSRStream(pipeline: pipeline, height: 32, width: 40, interval: 15) {
            checks += 1
            if checks == 6 { throw CancellationError() }
        }
        var thrown = false
        do { for i in 0..<16 { _ = try stream.push(Self.tinyFrame(i)) } } catch is CancellationError { thrown = true }
        #expect(thrown)
        #expect(stream.keyframes == 2 && stream.decoded == 3, "decoded \(stream.decoded) of 16 before the cancel took effect")
    }

    /// Non-finite keyframe latents (here NaN noise) stop the stream with a clear error before any frame is decoded.
    @Test(.heavy) func nonFiniteLatentStopsTheStream() throws {
        NativeRuntime.prepare()
        let pipeline = try Self.tinyPipeline()
        let stream = RelayVSRStream(pipeline: pipeline, height: 32, width: 40, interval: 3) { _ in
            MLXArray.zeros([1, 8, 10, 48], dtype: .float16) + MLXArray(Float.nan).asType(.float16)
        }
        #expect(throws: RelayVSRError.self) { _ = try stream.push(Self.tinyFrame(0)) }
        #expect(stream.decoded == 0)
    }

    /// Every pushed frame comes out exactly once and in order, across window boundaries (tiny random weights).
    @Test(.heavy) func streamEmitsOneFramePerInput() throws {
        NativeRuntime.prepare()
        let pipeline = try Self.tinyPipeline()
        for (interval, count) in [(15, 1), (15, 2), (15, 16), (15, 17), (15, 31), (3, 10), (1, 5)] {
            let stream = RelayVSRStream(pipeline: pipeline, height: 32, width: 40, interval: interval)
            var out: [MLXArray] = []
            for i in 0..<count { out += try stream.push(Self.tinyFrame(i)) }
            out += try stream.finish()
            #expect(out.count == count, "interval \(interval): \(count) in, \(out.count) out")
            #expect(out.allSatisfy { $0.shape == [1, 128, 160, 3] })
            #expect(stream.keyframes == (count == 1 ? 1 : 1 + (count - 1 + interval - 1) / interval))
        }
    }

    /// Per component against the maker's PyTorch code on MPS in BF16, on its own saved inputs and noise
    /// (lab/scripts/ref_capture.py). Bounds fixed before the run: relative L2 ≤ 0.05 and cosine ≥ 0.999 per component.
    /// RELAYVSR_WEIGHTS: the pinned snapshot; RELAYVSR_REFERENCE: reference-crop.safetensors; RELAYVSR_REPORT: JSON
    /// out; RELAYVSR_DTYPE: fp16 (default) or bf16.
    @Test(.heavy) func componentsMatchMakerReference() throws {
        let env = ProcessInfo.processInfo.environment
        guard let weights = env["RELAYVSR_WEIGHTS"], let referencePath = env["RELAYVSR_REFERENCE"] else { return }
        NativeRuntime.prepare()
        let dtype: DType = env["RELAYVSR_DTYPE"] == "bf16" ? .bfloat16 : .float16
        let ref = try loadArrays(url: URL(fileURLWithPath: referencePath))
        func r(_ k: String) throws -> MLXArray { try #require(ref[k], "reference lacks \(k)") }
        var report: [String: [String: Double]] = [:]
        func compare(_ name: String, _ a: MLXArray, _ b: MLXArray) {
            #expect(a.shape == b.shape, "\(name): \(a.shape) vs \(b.shape)")
            guard a.shape == b.shape else { return }
            let x = a.asType(.float32).flattened(), y = b.asType(.float32).flattened()
            let rel = (MLX.sqrt(((x - y) * (x - y)).sum()) / MLX.sqrt((y * y).sum())).item(Float.self)
            let cos = ((x * y).sum() / (MLX.sqrt((x * x).sum()) * MLX.sqrt((y * y).sum()))).item(Float.self)
            let finite = MLX.all(MLX.isFinite(x)).item(Bool.self)
            report[name] = ["rel_l2": Double(rel), "cosine": Double(cos), "finite": finite ? 1 : 0]
            print("RELAYVSR \(name) rel_l2=\(rel) cosine=\(cos) finite=\(finite)")
            #expect(finite && rel <= 0.05 && cos >= 0.999, "\(name): rel L2 \(rel), cosine \(cos)")
        }
        let directory = URL(fileURLWithPath: weights)
        let flash = try RelayVSRWeights.loadFlash(directory: directory, dtype: dtype)
        // Wan components run when the reference holds them (reference-crop); reference-flash holds the decoder only.
        var wan: WanDiT?
        if ref["wan_up"] != nil {
            let model = try RelayVSRWeights.loadWan(directory: directory, dtype: dtype)
            wan = model
            let pipeline = RelayVSRPipeline(wan: model, flash: flash)
            // Constants of the one step.
            let constants = try #require(pipeline.wan.constants)
            compare("wan.temb", constants.temb.reshaped([-1]), try r("wan_temb").reshaped([-1]))
            compare("wan.timestep_proj", constants.timestepProj.reshaped([-1]), try r("wan_timestep_proj").reshaped([-1]))
            compare("wan.text", constants.text, try r("wan_text"))
            // Wan: six keyframes through one state (the ring of four wraps), each on the reference's own input and noise.
            let ups = try r("wan_up"), noises = try r("wan_noise"), wanState = pipeline.wan.makeState()
            for j in 0..<ups.dim(0) {
                let up = ups[j].transposed(1, 2, 0).expandedDimensions(axis: 0) // NCHW → NHWC
                let noise = noises[j, 0..., 0].transposed(1, 2, 0).expandedDimensions(axis: 0)
                var taps: [String: MLXArray] = [:]
                let pred = pipeline.wan.step(lq: up.asType(dtype), noise: noise, state: wanState) { taps[$0] = $1 }
                eval(pred)
                let nchw = { (x: MLXArray) in x[0].transposed(2, 0, 1) }
                if j == 0 || j == 5 {
                    compare("wan.lq_proj.k\(j)", taps["lq_proj"]!, try r("wan_lq_proj")[j].expandedDimensions(axis: 0))
                    compare("wan.block0.k\(j)", taps["block0"]!, try r("wan_block0")[j].expandedDimensions(axis: 0))
                    compare("wan.block_last.k\(j)", taps["block_last"]!, try r("wan_block_last")[j].expandedDimensions(axis: 0))
                }
                compare("wan.pred.k\(j)", nchw(pred), try r("wan_pred")[j, 0..., 0])
                compare("wan.latent.k\(j)", nchw(noise - pred.asType(.float32)), try r("wan_latent")[j, 0..., 0])
            }
        }
        // Flash: the stream's windows on the reference's own keyframe latents (31 frames, window 16).
        let frames = try r("lr_frames"), latents = try r("stream_latent"), refRGB = try r("stream_rgb")
        let (h, w) = (frames.dim(1), frames.dim(2))
        let lr = { (i: Int) in (frames[i].asType(.float32) / 127.5 - 1).expandedDimensions(axis: 0).asType(dtype) }
        let conditions = (0..<latents.dim(0)).map { flash.prepare(latent: latents[$0, 0..., 0].transposed(1, 2, 0).expandedDimensions(axis: 0).asType(dtype)) }
        var outs: [MLXArray] = []
        var start = 0, k = 0
        while start < frames.dim(0) - 1 {
            let end = min(start + 15, frames.dim(0) - 1), state = flash.begin(start: conditions[k], end: conditions[k + 1])
            for i in start...end {
                var taps: [String: MLXArray] = [:]
                let y = flash.decode(lr(i), state: state) { taps[$0] = $1 }
                eval(y)
                if i == 0 { compare("flash.lr_encoder.f0", taps["lr_encoder"]!, try r("flash_lr_encoder_first")) }
                if i > start || start == 0 { outs.append(y) }
            }
            start = end; k += 1
        }
        let rgb = stacked(outs.map { $0[0].transposed(2, 0, 1) }, axis: 0)
        for (name, range) in [("flash.rgb.window0", 0..<16), ("flash.rgb.window1", 16..<31)] { compare(name, rgb[range], refRGB[range]) }
        compare("flash.rgb.f15_keyframe", rgb[15], refRGB[15])
        // Stream end to end (diagnostic): the port's own Wan and Flash, the reference's noise.
        if let wan, let streamNoise = ref["stream_noise"] {
            let stream = RelayVSRStream(pipeline: RelayVSRPipeline(wan: wan, flash: flash), height: h, width: w, interval: 15) { j in
                streamNoise[j, 0..., 0].transposed(1, 2, 0).expandedDimensions(axis: 0)
            }
            var e2e: [MLXArray] = []
            for i in 0..<frames.dim(0) { e2e += try stream.push(lr(i)) }
            e2e += try stream.finish()
            compare("stream.rgb.end_to_end", stacked(e2e.map { $0[0].transposed(2, 0, 1) }, axis: 0), refRGB)
        }
        if let out = env["RELAYVSR_REPORT"] {
            let json = try JSONSerialization.data(withJSONObject: ["dtype": dtype == .float16 ? "fp16" : "bf16", "components": report], options: [.prettyPrinted, .sortedKeys])
            try json.write(to: URL(fileURLWithPath: out))
        }
    }
}
