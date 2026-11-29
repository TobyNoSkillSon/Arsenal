// SPDX-License-Identifier: MIT
// Opt-in live check of Heimdall's compute flag on a real worker generating on the GPU (never in the default suite):
// ARSENAL_LIVE_YIELD_WORKER=<arsenal-worker-voices> ARSENAL_LIVE_YIELD_MODEL=<model folder> ARSENAL_LIVE_YIELD_WEIGHTS=<bf16
// snapshot> [ARSENAL_LIVE_YIELD_REFERENCE=<wav> ARSENAL_LIVE_YIELD_REFERENCE_TEXT=<words>] ARSENAL_LIVE_YIELD_OUT=<result json> scripts/test.sh --filter liveRealWorkerPausesOnRed
// A fake speaker writes red and green into a lab Heimdall folder while the worker streams speech (no sound is played).
import Foundation
import Testing
import Darwin
@testable import ArsenalCore

actor LiveFrames {
    var times: [Double] = []
    func add() { times.append(Date().timeIntervalSince1970) }
}

extension RuntimeTimingTests {
    @Test(.enabled(if: ProcessInfo.processInfo.environment["ARSENAL_LIVE_YIELD_WORKER"] != nil))
    static func liveRealWorkerPausesOnRed() async throws {
        let env = ProcessInfo.processInfo.environment
        let worker = try #require(env["ARSENAL_LIVE_YIELD_WORKER"]), model = try #require(env["ARSENAL_LIVE_YIELD_MODEL"])
        let weights = try #require(env["ARSENAL_LIVE_YIELD_WEIGHTS"])
        let lab = FileManager.default.temporaryDirectory.appendingPathComponent("arsenal-yield-live-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: lab) }
        let link = HeimdallLink(data: lab.appendingPathComponent("heimdall", isDirectory: true))
        try FileManager.default.createDirectory(at: link.compute, withIntermediateDirectories: true)
        func flag(_ state: String, seq: Int) throws {
            let t = Date().timeIntervalSince1970
            let text = #"{"version":1,"state":"\#(state)","seq":\#(seq),"holder":"heimdall","pid":\#(getpid()),"reason":"live test","since":\#(t),"expires":\#(t + 10)}"#
            let tmp = link.compute.appendingPathComponent("flag.tmp"); try Data(text.utf8).write(to: tmp); _ = rename(tmp.path, link.flag.path)
        }
        try flag("green", seq: 0)
        let support = lab.appendingPathComponent("support").path
        let launch = WorkerLaunch(
            executable: URL(fileURLWithPath: worker), kind: "voices", runner: "native",
            environment: ["ARSENAL_SUPPORT_DIR": support, "ARSENAL_CACHE_DIR": support + "/cache", "PATH": "/usr/bin:/bin", "HF_HUB_OFFLINE": "1"],
            log: lab.appendingPathComponent("worker.log"))
        let w = WorkerProcess(computeFlag: ComputeFlag(link: link)); try await w.start(launch, handshakeTimeout: 60)
        let loadStart = Date()
        _ = try await w.request(
            op: "load", params: ["model_dir": .string(model), "weights_dir": .string(weights), "dtype": "bf16", "fast": false, "config": ["settings": [:], "kernels": []]],
            timeout: 300)
        let loadS = Date().timeIntervalSince(loadStart)
        // A model that clones a voice gets a reference clip (ARSENAL_LIVE_YIELD_REFERENCE and _REFERENCE_TEXT).
        let reference: JSONValue =
            env["ARSENAL_LIVE_YIELD_REFERENCE"].map { ["path": .string($0), "text": .string(env["ARSENAL_LIVE_YIELD_REFERENCE_TEXT"] ?? "")] } ?? .null
        let frames = LiveFrames()
        let text =
            "Arsenal keeps working while Heimdall listens. When Jarvis speaks, every model in Arsenal waits at the step it reached, and it goes on from there the moment he is done. Nothing is cancelled, nothing is lost, and the memory stays where it was. This sentence is long on purpose, so the generation runs for several seconds and the pause can be seen in the middle of it."
        var params: JSONObject = ["text": .string(text), "stream": true, "language": "english", "seed": 7]
        if reference != .null { params["reference"] = reference }
        let started = Date()
        let job = Task {
            try await w.request(
                op: "speak", params: params, timeout: 120,
                sink: { frame in if case .binary = frame { await frames.add() } })
        }
        // Red once speech is streaming, for three seconds.
        while await frames.times.count < 3, Date().timeIntervalSince(started) < 60 { try await Task.sleep(for: .milliseconds(20)) }
        try flag("red", seq: 1)
        let red = Date().timeIntervalSince1970
        try await Task.sleep(for: .seconds(3))
        let pausedDuringRed = await w.paused
        try flag("green", seq: 1)
        let green = Date().timeIntervalSince1970
        let result = try await job.value
        let times = await frames.times
        let lastBeforeGreen = times.filter { $0 < green }.max() ?? red
        let firstAfterGreen = times.first { $0 >= green }
        let report: [String: Any] = [
            "load_s": loadS, "frames": times.count, "frames_before_red": times.filter { $0 < red }.count,
            "pause_latency_s": max(0, lastBeforeGreen - red), "frames_inside_red_after_200ms": times.filter { $0 > red + 0.2 && $0 < green }.count,
            "resume_latency_s": firstAfterGreen.map { $0 - green } ?? -1, "paused_during_red": pausedDuringRed, "pauses": await w.pauses,
            "job_s": Date().timeIntervalSince(started), "duration_s": result["duration_s"]?.number ?? -1, "ack": (try? String(contentsOf: link.ack, encoding: .utf8)) ?? ""
        ]
        if let out = env["ARSENAL_LIVE_YIELD_OUT"] {
            try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: out))
        }
        await w.unload()
        #expect(pausedDuringRed)
        #expect(times.filter { $0 > red + 0.2 && $0 < green }.isEmpty, "no audio was generated inside the red after 200 ms")
        #expect(firstAfterGreen != nil, "generation went on after green")
        #expect((result["duration_s"]?.number ?? 0) > 5)
    }
}
