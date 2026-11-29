// SPDX-License-Identifier: MIT
// Heimdall's red/green compute flag (docs/HEIMDALL.md). The reader's rule on the
// fixtures Heimdall's `compute_flag_tests.rs` checks too, and a stub worker generating in steps that pauses on red and
// goes on from where it stopped on green.
import Foundation
import Testing
import Darwin
import os
@testable import ArsenalCore

private let now = 1_800_000_000.0
private func flagJSON(_ state: String, since: Double, expires: Double, pid: Int32 = 42, version: Int = 1) -> Data {
    Data(#"{"version":\#(version),"state":"\#(state)","seq":7,"holder":"heimdall","pid":\#(pid),"reason":"Jarvis speech","since":\#(since),"expires":\#(expires)}"#.utf8)
}

@Test func computeFlagReaderSeesRedOnlyForALiveFreshRed() {
    let at = Date(timeIntervalSince1970: now), alive: (Int32) -> Bool = { _ in true }
    #expect(ComputeFlag.isRed(flagJSON("red", since: now - 1, expires: now + 9), now: at, alive: alive) == (true, 7))
    #expect(!ComputeFlag.isRed(flagJSON("green", since: now - 1, expires: now + 9), now: at, alive: alive).red)
    #expect(!ComputeFlag.isRed(flagJSON("red", since: now - 11, expires: now), now: at, alive: alive).red, "expires is exclusive")
    #expect(!ComputeFlag.isRed(flagJSON("red", since: now - 181, expires: now + 9), now: at, alive: alive).red, "never past 180 s")
    #expect(ComputeFlag.isRed(flagJSON("red", since: now - 180, expires: now + 9), now: at, alive: alive).red)
    #expect(!ComputeFlag.isRed(flagJSON("red", since: now - 1, expires: now + 9), now: at, alive: { _ in false }).red, "Heimdall crashed")
    for data in [
        nil, Data(), Data("{}".utf8), Data("not json".utf8), flagJSON("red", since: now - 1, expires: now + 9, version: 2), flagJSON("amber", since: now - 1, expires: now + 9)
    ] {
        #expect(!ComputeFlag.isRed(data, now: at, alive: alive).red)
    }
    #expect(ComputeFlag.pidAlive(getpid()))
    #expect(!ComputeFlag.pidAlive(0))
}

/// A Heimdall data folder of its own, and the flag file Heimdall would write there.
private struct LabHeimdall {
    let link: HeimdallLink
    init() throws {
        link = HeimdallLink(data: FileManager.default.temporaryDirectory.appendingPathComponent("arsenal-heimdall-\(UUID().uuidString)", isDirectory: true))
        try FileManager.default.createDirectory(at: link.compute, withIntermediateDirectories: true)
    }
    func write(_ state: String, seq: Int = 1, ttl: Double = 10) throws {
        let t = Date().timeIntervalSince1970
        let text = #"{"version":1,"state":"\#(state)","seq":\#(seq),"holder":"heimdall","pid":\#(getpid()),"reason":"Jarvis speech","since":\#(t),"expires":\#(t + ttl)}"#
        let tmp = link.compute.appendingPathComponent("flag.json.tmp")
        try Data(text.utf8).write(to: tmp); _ = rename(tmp.path, link.flag.path)
    }
    func ack() -> [String: Any]? {
        (try? Data(contentsOf: link.ack)).flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
    }
    func remove() { try? FileManager.default.removeItem(at: link.data) }
}

/// Heimdall T3 writes its flag in `Heimdall T3`, and Arsenal 1.0.4 read only `Heimdall`, so a FLUX 3 run never paused
/// for its speech. The link follows the folder whose
/// flag was written last, and a red there pauses every job.
@Test func aRedFromHeimdallT3PausesJobsWhicheverEditionFolderItIsIn() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("arsenal-editions-\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let (t3, old) = (root.appendingPathComponent("Heimdall T3", isDirectory: true), root.appendingPathComponent("Heimdall", isDirectory: true))
    let link = HeimdallLink(candidates: [t3, old])
    #expect(link.data == t3, "nothing written yet: the first")
    func write(_ dir: URL, _ state: String, age: Double) throws {
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("compute"), withIntermediateDirectories: true)
        let t = Date().timeIntervalSince1970
        let url = dir.appendingPathComponent("compute/flag.json")
        let text =
            #"{"version":1,"state":"\#(state)","seq":3,"holder":"heimdall","pid":\#(getpid()),"#
            + #""reason":"Jarvis speech","since":\#(t),"expires":\#(t + 10)}"#
        try Data(text.utf8).write(to: url)
        try FileManager.default.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -age)], ofItemAtPath: url.path)
    }
    // An old edition's leftover green, and the running Heimdall T3's red written after it.
    try write(old, "green", age: 3600)
    try write(t3, "red", age: 0)
    #expect(link.data == t3)
    let flag = ComputeFlag(link: link, pollInterval: .seconds(60))
    let paused = OSAllocatedUnfairLock(initialState: 0)
    let token = UUID()
    flag.join(token, pause: { paused.withLock { $0 += 1 } }, resume: {})
    defer { flag.leave(token) }
    #expect(flag.red)
    #expect(paused.withLock { $0 } == 1, "the job paused at once")
    #expect(FileManager.default.fileExists(atPath: t3.appendingPathComponent("compute/arsenal.json").path), "Arsenal's answer goes beside the flag it read")
    // The other way round: the folder written last wins.
    let pinned = link.resolved
    try write(old, "red", age: 0)
    try write(t3, "green", age: 3600)
    #expect(link.data == old)
    #expect(pinned.data == t3, "an exchange already started keeps its folder")
    let second = ComputeFlag(link: link, pollInterval: .seconds(60)), secondToken = UUID()
    second.join(secondToken, pause: { paused.withLock { $0 += 1 } }, resume: {})
    defer { second.leave(secondToken) }
    #expect(paused.withLock { $0 } == 2, "a red in the second folder pauses too")
    // An ask written before the change is renewed, answered and released where it was written.
    let ask = HeimdallYield(link: pinned)
    try ask.ask(model: "flux", name: "FLUX", bytes: 1e9)
    let need = t3.appendingPathComponent("memory-needs/arsenal-flux.json")
    #expect(FileManager.default.fileExists(atPath: need.path))
    #expect(try ask.renew(model: "flux"))
    ask.release(model: "flux")
    #expect(!FileManager.default.fileExists(atPath: need.path))
    // Leftovers of a dead Arsenal go from every edition's folder at launch.
    for dir in [t3, old] {
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("memory-needs"), withIntermediateDirectories: true)
        try Data(#"{"bytes":1,"why":"Arsenal X","yield":true,"pid":0}"#.utf8).write(to: dir.appendingPathComponent("memory-needs/arsenal-x.json"))
    }
    _ = HeimdallYieldState(link: link)
    for dir in [t3, old] { #expect(!FileManager.default.fileExists(atPath: dir.appendingPathComponent("memory-needs/arsenal-x.json").path)) }
}

actor StepTimes {
    var times: [Date] = []
    func add() { times.append(Date()) }
    func between(_ a: Date, _ b: Date) -> Int { times.filter { $0 > a && $0 < b }.count }
}

extension RuntimeTimingTests {
    /// The whole cycle: green, Arsenal runs; red, it pauses; green again, it goes on. The job
    /// finishes whole, its stall deadline (0.3 s) never fires during a 1 s red, and no step arrives inside the red after
    /// the pause bound.
    @Test static func aJobPausesOnRedAndGoesOnFromWhereItStoppedOnGreen() async throws {
        let heimdall = try LabHeimdall(); defer { heimdall.remove() }
        try heimdall.write("green")
        let flag = ComputeFlag(link: heimdall.link)
        let w = WorkerProcess(computeFlag: flag); try await w.start(stubLaunch("image"))
        let steps = StepTimes()
        let job = Task {
            try await w.request(op: "test_steps", params: ["steps": 40, "step_ms": 20], timeout: 0.3, sink: { _ in await steps.add() })
        }
        try await Task.sleep(for: .milliseconds(200))
        try heimdall.write("red")
        let red = Date()
        try await Task.sleep(for: .milliseconds(1000))
        #expect(await w.paused)
        #expect(heimdall.ack()?["state"] as? String == "paused")
        let before = await steps.times.count
        try heimdall.write("green", seq: 1)
        let green = Date()
        let result = try await job.value
        #expect(result["steps"]?.number == 40, "the job finished whole")
        #expect(await steps.times.count == 40)
        // The pause comes within the poll (50 ms) plus the step in flight (20 ms); allow 150 ms on a busy Mac.
        #expect(await steps.between(red.addingTimeInterval(0.15), green) == 0)
        #expect(before > 0 && before < 40, "it had started and was not done when red went up")
        #expect(await w.pauses == 1)
        #expect(!(await w.paused))
        #expect(heimdall.ack()?["state"] as? String == "running")
        #expect(flag.memberCount == 0, "no job: nothing reads the flag")
        await w.unload()
    }

    /// A red Heimdall stopped refreshing (it crashed or hung) lapses by itself; a red from a dead Heimdall never stops
    /// anything.
    @Test static func aStaleRedLapsesAndADeadHeimdallsRedIsIgnored() async throws {
        let heimdall = try LabHeimdall(); defer { heimdall.remove() }
        let w = WorkerProcess(computeFlag: ComputeFlag(link: heimdall.link)); try await w.start(stubLaunch("image"))
        try heimdall.write("red", ttl: 0.5)
        let started = Date()
        let result = try await w.request(op: "test_steps", params: ["steps": 10, "step_ms": 20], timeout: 5)
        #expect(result["steps"]?.number == 10)
        let took = Date().timeIntervalSince(started)
        #expect(took > 0.3 && took < 3, "paused until the red expired, then ran: \(took) s")
        let dead = ComputeFlag(link: heimdall.link, alive: { _ in false })
        let w2 = WorkerProcess(computeFlag: dead); try await w2.start(stubLaunch("image"))
        try heimdall.write("red")
        _ = try await w2.request(op: "test_steps", params: ["steps": 5, "step_ms": 10], timeout: 2)
        #expect(await w2.pauses == 0)
        await w.unload(); await w2.unload()
    }

    /// Cancel and unload never wait for green: the worker is let go so it can stop.
    @Test static func cancelAndUnloadDuringRedStillEnd() async throws {
        let heimdall = try LabHeimdall(); defer { heimdall.remove() }
        try heimdall.write("red")
        let w = WorkerProcess(cancellationGrace: 0.5, computeFlag: ComputeFlag(link: heimdall.link)); try await w.start(stubLaunch("image"))
        let pid = await w.pid
        let job = Task { try await w.request(op: "test_steps", params: ["steps": 20, "step_ms": 10], timeout: 5) }
        try await Task.sleep(for: .milliseconds(300))
        #expect(await w.paused)
        job.cancel()
        do { _ = try await job.value; Issue.record("cancelled job succeeded") } catch {}
        #expect(!(await w.paused))
        let started = Date()
        await w.unload(grace: 0.5)
        #expect(await w.exited); #expect(kill(pid, 0) == -1)
        #expect(Date().timeIntervalSince(started) < 5)
    }

    /// A job paused before its first result gets its first-result deadline back on green, not the shorter stall deadline
    /// (review: a model warming up when Jarvis spoke was cancelled as stalled).
    @Test static func aJobPausedBeforeItsFirstResultKeepsTheFirstResultDeadline() async throws {
        let heimdall = try LabHeimdall(); defer { heimdall.remove() }
        try heimdall.write("red")
        let w = WorkerProcess(computeFlag: ComputeFlag(link: heimdall.link)); try await w.start(stubLaunch("image"))
        let job = Task { try await w.request(op: "test_steps", params: ["steps": 1, "step_ms": 600], timeout: 0.3, firstResponseTimeout: 3) }
        try await Task.sleep(for: .milliseconds(500))
        #expect(await w.paused)
        try heimdall.write("green")
        // Its one step and reply come up to 600 ms after green: past the 0.3 s stall, inside the 3 s first-result deadline.
        #expect(try await job.value["steps"]?.number == 1)
        await w.unload()
    }

    /// Control requests and idle workers take no part: no job, no flag reading, no stop.
    @Test static func controlRequestsAndIdleWorkersAreNeverPaused() async throws {
        let heimdall = try LabHeimdall(); defer { heimdall.remove() }
        try heimdall.write("red")
        let flag = ComputeFlag(link: heimdall.link)
        let w = WorkerProcess(computeFlag: flag); try await w.start(stubLaunch("image"))
        #expect(try await w.request(op: "ping", timeout: 1)["ok"] == true)
        #expect(try await w.request(op: "status", timeout: 1)["ok"] == true)
        #expect(await w.pauses == 0)
        #expect(flag.memberCount == 0)
        await w.unload()
    }
}
