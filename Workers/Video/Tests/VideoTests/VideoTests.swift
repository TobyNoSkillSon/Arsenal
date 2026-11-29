// SPDX-License-Identifier: MIT
import AVFoundation
import Foundation
import ArsenalWire
import IntegrationKit
import LTXVideo
import MLX
@testable import VideoWorker
import Testing

/// Inference-free checks of the LTX-2.5 Fast adapter: request validation and geometry, registration, progress events,
/// the MP4 writer (on the CPU) and the folder's declarations. The real-weight run is `ltxGeneratesAClip` (heavy, opt-in).
@Suite struct VideoRequestTests {
    @Test func defaultsAreTheMeasuredVerticalFiveSecondClip() throws {
        let r = try VideoRequest.parse("generate_video", ["prompt": "A cat"], randomSeed: { 7 })
        #expect(r == VideoRequest(prompt: "A cat", width: 512, height: 896, frames: 121, fps: 24, seed: 7, image: nil))
    }

    @Test func durationRoundsToEightFrameStepsPlusOne() {
        #expect(VideoRequest.frames(duration: 5, fps: 24) == 121)
        #expect(VideoRequest.frames(duration: 10, fps: 24) == 241)
        #expect(VideoRequest.frames(duration: 1, fps: 25) == 25)
        #expect(VideoRequest.frames(duration: 2, fps: 30) == 65)
        for d in stride(from: 1.0, through: 10.0, by: 0.5) { for fps in [24.0, 25, 30] { #expect((VideoRequest.frames(duration: d, fps: fps) - 1) % 8 == 0) } }
    }

    @Test func sidesMustBeMultiplesOf64InRange() throws {
        let bads: [JSONObject] = [["width": 500], ["height": 992], ["width": 192], ["width": 1344], ["height": 512.5]]
        for bad in bads {
            var input: JSONObject = ["prompt": "x"]
            for (k, v) in bad { input[k] = v }
            #expect(throws: WorkerFailure.self) { try VideoRequest.parse("generate_video", input) }
        }
        let wide = try VideoRequest.parse("generate_video", ["prompt": "x", "width": 1280, "height": 704, "duration": 2, "seed": 1])
        #expect(wide.width == 1280 && wide.height == 704 && wide.frames == 49)
    }

    @Test func largeLongRequestsAreRefusedNotSwapped() throws {
        #expect(throws: WorkerFailure.self) { try VideoRequest.parse("generate_video", ["prompt": "x", "width": 1280, "height": 1280, "duration": 10]) }
        // The bound itself: 512 x 896 for 10 s passes.
        _ = try VideoRequest.parse("generate_video", ["prompt": "x", "width": 512, "height": 896, "duration": 10, "seed": 0])
    }

    @Test func promptSeedFpsAndDurationAreChecked() {
        let bad: [JSONObject] = [
            ["prompt": "   "], [:], ["prompt": "x", "seed": -1], ["prompt": "x", "seed": 4294967296], ["prompt": "x", "seed": 1.5],
            ["prompt": "x", "fps": 60], ["prompt": "x", "duration": 0.5], ["prompt": "x", "duration": 11]
        ]
        for input in bad { #expect(throws: WorkerFailure.self) { try VideoRequest.parse("generate_video", input) } }
    }

    @Test func imageToVideoNeedsAnImagePathAndGenerateIgnoresOne() throws {
        #expect(throws: WorkerFailure.self) { try VideoRequest.parse("image_to_video", ["prompt": "x"]) }
        let r = try VideoRequest.parse("image_to_video", ["prompt": "x", "image": ["path": "/tmp/a.png"], "seed": 3])
        #expect(r.image?.path == "/tmp/a.png")
        #expect(try VideoRequest.parse("generate_video", ["prompt": "x", "image": ["path": "/tmp/a.png"], "seed": 3]).image == nil)
        #expect(throws: WorkerFailure.self) { try VideoRequest.parse("edit", ["prompt": "x"]) }
    }

    @Test func everyAcceptedRequestHasATwoStageGeometry() throws {
        // Two stages: half size must be a whole number of 32-pixel latent cells, frames 8k+1.
        for w in stride(from: 256, through: 1280, by: 64) {
            let r = try VideoRequest.parse("generate_video", ["prompt": "x", "width": .number(Double(w)), "height": 256, "duration": 1, "seed": 0])
            #expect((r.width / 2) % 32 == 0 && (r.height / 2) % 32 == 0 && (r.frames - 1) % 8 == 0)
        }
    }
}

@Suite struct VideoWorkerTests {
    init() { if let path = ProcessInfo.processInfo.environment["ARSENAL_TEST_METALLIB"] { setTestMetallib(URL(fileURLWithPath: path)) } }

    @Test func registersOneAdapterForTheFolderArchitecture() throws {
        let registration = try NativeRegistration.resolve(checkpoint: [:], architecture: "ltx2.5", registrations: VideoWorker.registrations)
        let model = registration.make()
        #expect(model.architecture == "ltx2.5")
        #expect(model.operations == ["generate_video", "image_to_video"])
        #expect(registration.conversion == nil, "the vendor int8 pack is served as pinned")
        #expect(model.parameters.isEmpty, "nothing resident before load")
    }

    @Test func runBeforeLoadAndOtherPrecisionsAreRefused() throws {
        let model = LTXAdapter()
        #expect(throws: WorkerFailure.self) { _ = try model.run("generate_video", input: ["prompt": "x"], cancellation: NativeCancellation(), emit: { _ in }) }
        let folder = FileManager.default.temporaryDirectory
        let fp16 = try NativeLoadContext(["weights_dir": .string(folder.path), "model_dir": .string(folder.path), "dtype": "fp16"])
        #expect(throws: WorkerFailure.self) { try model.load(fp16, cancellation: NativeCancellation()) }
        let int8 = try NativeLoadContext(["weights_dir": .string(folder.path), "model_dir": .string(folder.path), "dtype": "int8"])
        #expect(throws: WorkerFailure.self) { try model.load(int8, cancellation: NativeCancellation()) } // no gemma4-12b-ltx-v1/
    }

    @Test func transformerComesFromItsAssetThenBesideThePack() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("ltx-asset-\(UUID().uuidString)")
        let pack = root.appendingPathComponent("pack"), asset = root.appendingPathComponent("asset")
        defer { try? FileManager.default.removeItem(at: root) }
        for dir in [pack, asset] { try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true) }
        #expect(throws: WorkerFailure.self) { try LTXAdapter.transformerPath(weights: pack, assets: ["transformer": asset]) }
        FileManager.default.createFile(atPath: pack.appendingPathComponent(LTXAdapter.transformerFile).path, contents: Data())
        #expect(try LTXAdapter.transformerPath(weights: pack, assets: ["transformer": asset]).deletingLastPathComponent().lastPathComponent == "pack")
        FileManager.default.createFile(atPath: asset.appendingPathComponent(LTXAdapter.transformerFile).path, contents: Data())
        #expect(try LTXAdapter.transformerPath(weights: pack, assets: ["transformer": asset]).deletingLastPathComponent().lastPathComponent == "asset")
    }

    @Test func progressEventsCarryPhaseStepAndStage() {
        let e = VideoProgress.event(.init(phase: .denoise, step: 3, totalSteps: 8, stage: 1, totalStages: 2))
        #expect(e["event"]?.string == "progress" && e["label"]?.string == "Generating" && e["phase"]?.string == "denoise")
        #expect(e["step"]?.number == 3 && e["total"]?.number == 8 && e["stage"]?.number == 1 && e["stages"]?.number == 2)
        #expect(VideoProgress.event(.init(phase: .encode))["step"] == nil)
    }

    @Test func cancellationStopsTheTaskAndReportsCancelled() throws {
        let cancellation = NativeCancellation()
        cancellation.cancel()
        #expect(throws: WorkerFailure.self) {
            try VideoRuntime.wait(cancellation: cancellation) {
                try await Task.sleep(nanoseconds: 30_000_000_000); return 1
            }
        }
        #expect(try VideoRuntime.wait(cancellation: NativeCancellation()) { 41 + 1 } == 42)
    }

    @Test func relaysProgressOnTheCallingThread() throws {
        var seen: [LTX2Progress.Phase] = []
        _ = try VideoRuntime.wait(
            cancellation: NativeCancellation(), progress: { seen.append($0.phase) },
            body: { () async throws -> Int in
                LTX2Progress.sink?(.init(phase: .denoise, step: 1, totalSteps: 8))
                try await Task.sleep(nanoseconds: 600_000_000)
                return 0
            })
        #expect(seen == [.denoise])
    }

    /// Frames and a 48 kHz stereo track in, an MP4 with one H.264 track and one AAC track of the right length out.
    /// The tensors are evaluated on the CPU: no GPU work in the default suite.
    @Test func writesAnMP4WithVideoAndSound() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("ltx-writer-\(UUID().uuidString).mp4")
        defer { try? FileManager.default.removeItem(at: url) }
        try Device.withDefaultDevice(.cpu) {
            let frames = 17
            let ramp = MLXArray(0..<Int32(frames)).asType(.float32).reshaped(1, 1, frames, 1, 1) / Float(frames) * 2 - 1
            let video = broadcast(ramp, to: [1, 3, frames, 64, 128])
            let t = MLXArray(0..<Int32(48_000 * frames / 24)).asType(.float32) / 48_000
            let tone = (sin(t * 2 * Float.pi * 440) * 0.2).reshaped(1, 1, -1)
            let audio = concatenated([tone, tone], axis: 1)
            try VideoFrames.write(LTX2Pipeline.Output(video: video, audio: audio), to: url, fps: 24, cancellation: NativeCancellation())
        }
        let asset = AVURLAsset(url: url)
        let videoTracks = try await asset.loadTracks(withMediaType: .video), audioTracks = try await asset.loadTracks(withMediaType: .audio)
        #expect(videoTracks.count == 1 && audioTracks.count == 1)
        let size = try await videoTracks[0].load(.naturalSize)
        #expect(size.width == 128 && size.height == 64)
        let seconds = try await asset.load(.duration).seconds
        #expect(abs(seconds - 17.0 / 24) < 0.1, "\(seconds)")
    }

    @Test func initFrameIsUprightAspectFilledAndScaled() throws {
        // 4x2 image, top row red and bottom row blue, filled into 2x2: centre crop keeps both rows, top stays red.
        let pixels: [UInt8] = [255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255]
        let provider = CGDataProvider(data: Data(pixels) as CFData)!
        let image = CGImage(
            width: 4, height: 2, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 16, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue), provider: provider, decode: nil, shouldInterpolate: false,
            intent: .defaultIntent)!
        try Device.withDefaultDevice(.cpu) {
            let frame = try VideoFrames.initFrame(image, width: 2, height: 2).asType(.float32)
            #expect(frame.shape == [1, 3, 1, 2, 2])
            #expect(frame[0, 0, 0, 0, 0].item(Float.self) > 0.9, "top row red")
            #expect(frame[0, 2, 0, 1, 0].item(Float.self) > 0.9, "bottom row blue")
            #expect(frame.min().item(Float.self) >= -1 && frame.max().item(Float.self) <= 1)
        }
    }
}

/// The folder as Arsenal reads it: pins, the asset, the declared tasks and operations.
@Suite struct VideoFolderTests {
    static let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../../../models/ltx-2.5-fast").standardizedFileURL

    @Test func folderDeclaresTheVideoKindTasksAndPins() throws {
        let text = try String(contentsOf: Self.folder.appendingPathComponent("model.toml"), encoding: .utf8)
        for line in [
            #"kind = "video""#, #"architecture = "ltx2.5""#, #"worker = "video""#, #"tasks = ["generate_video", "text_to_video", "image_to_video"]"#,
            #"assets = ["transformer"]"#, #"repo = "mlx-community/ltx-2.5-mlx-q8""#, #"revision = "e7834275f7467b9b3c9425e308db815947e77b27""#,
            #"repo = "mlx-community/ltx-2.5-mlx-ditq8""#, #"revision = "5724211c8d1600f15062c9c9667440325f252220""#,
            #""transformer-distilled.safetensors" = "3ec5ee0bdf03c00bcbd28e3770994267b028054991e015d1875a8e74cc0aea80""#,
            #"commercial = false"#, #"name = "generate_video""#, #"name = "image_to_video""#
        ] {
            #expect(text.contains(line), "\(line)")
        }
        for file in ["README.md", "settings.toml", "gate/gate.toml", "bench/bench.toml", "ops/generate_video.input.json", "ops/image_to_video.input.json"] {
            #expect(FileManager.default.fileExists(atPath: Self.folder.appendingPathComponent(file).path), "\(file)")
        }
    }

    @Test func operationSchemasMatchTheAdapterBounds() throws {
        let data = try Data(contentsOf: Self.folder.appendingPathComponent("ops/generate_video.input.json"))
        let schema = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let properties = try #require(schema["properties"] as? [String: [String: Any]])
        #expect(properties["width"]?["minimum"] as? Int == VideoRequest.sides.lowerBound && properties["width"]?["maximum"] as? Int == VideoRequest.sides.upperBound)
        #expect(properties["width"]?["multipleOf"] as? Int == 64 && properties["height"]?["multipleOf"] as? Int == 64)
        #expect(properties["duration"]?["maximum"] as? Double == VideoRequest.durations.upperBound)
        #expect(Set((properties["fps"]?["enum"] as? [Double]) ?? []) == VideoRequest.rates)
        #expect(schema["required"] as? [String] == ["prompt"])
    }
}

/// One real generation through the adapter, as the worker runs it: opt-in (`scripts/test.sh --heavy --filter
/// VideoHeavyTests` with ARSENAL_LTX_WEIGHTS = the int8 pack folder and ARSENAL_LTX_TRANSFORMER = the transformer folder).
/// Small on purpose: 256 x 448, 1 s. About 22 GB of memory.
@Suite(.serialized) struct VideoHeavyTests {
    init() { if let path = ProcessInfo.processInfo.environment["ARSENAL_TEST_METALLIB"] { setTestMetallib(URL(fileURLWithPath: path)) } }

    static let env = ProcessInfo.processInfo.environment

    @Test(.heavy, .enabled(if: env["ARSENAL_LTX_WEIGHTS"] != nil && env["ARSENAL_LTX_TRANSFORMER"] != nil))
    func ltxGeneratesAClip() async throws {
        let model = LTXAdapter()
        let out = FileManager.default.temporaryDirectory.appendingPathComponent("ltx-heavy-\(UUID().uuidString)")
        defer { model.unload(); try? FileManager.default.removeItem(at: out) }
        let context = try NativeLoadContext([
            "weights_dir": .string(Self.env["ARSENAL_LTX_WEIGHTS"]!), "model_dir": .string(VideoFolderTests.folder.path), "dtype": "int8",
            "assets": ["transformer": .string(Self.env["ARSENAL_LTX_TRANSFORMER"]!)]
        ])
        try model.load(context, cancellation: NativeCancellation())
        var events = 0
        let reply = try model.run(
            "generate_video",
            input: ["prompt": "A red apple on a wooden table, soft daylight.", "width": 256, "height": 448, "duration": 1, "seed": 1, "out_dir": .string(out.path)],
            cancellation: NativeCancellation(), emit: { _ in events += 1 })
        let file = try #require(reply["files"]?.array?.first?.object)
        let asset = AVURLAsset(url: URL(fileURLWithPath: try #require(file["path"]?.string)))
        #expect(try await asset.loadTracks(withMediaType: .video).count == 1)
        #expect(try await asset.loadTracks(withMediaType: .audio).count == 1)
        #expect(reply["frames"]?.number == 25 && events > 3)
    }
}
