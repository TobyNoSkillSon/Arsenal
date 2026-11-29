// SPDX-License-Identifier: MIT
// Arsenal asks Heimdall for room (docs/HEIMDALL.md, "RAM yield").
import Foundation
import Testing
import Darwin
@testable import ArsenalCore

@Test func heimdallLinkIsOnlyTheRealOneForTheInstalledApp() {
    let lab = HeimdallLink.forProcess(environment: ["ARSENAL_HEIMDALL_DIR": "/tmp/lab-heimdall"], bundlePath: "/usr/bin")
    #expect(lab?.flag.path == "/tmp/lab-heimdall/compute/flag.json")
    #expect(lab?.needs.path == "/tmp/lab-heimdall/memory-needs")
    // Every edition's folder, Heimdall T3's first.
    let installed = HeimdallLink.forProcess(environment: [:], bundlePath: "/Applications/Arsenal.app")
    #expect(installed?.candidates.map(\.lastPathComponent) == ["Heimdall T3", "Heimdall", "Heimdall Alpha"])
    #expect(installed?.candidates.allSatisfy { $0.deletingLastPathComponent().path.hasSuffix("Library/Application Support") } == true)
    // Tests, tools and lab apps on an isolated support folder never touch the real Heimdall.
    #expect(HeimdallLink.forProcess(environment: [:], bundlePath: "/tmp/.build/debug") == nil)
    #expect(HeimdallLink.forProcess(environment: ["ARSENAL_SUPPORT_DIR": "/tmp/s"], bundlePath: "/tmp/Arsenal.app") == nil)
}

@Test func theNeedFileIsTheOneHeimdallReadsAsAnAsk() throws {
    let now = Date(timeIntervalSince1970: 1_800_000_000)
    let body = try #require(try JSONSerialization.jsonObject(with: HeimdallYield.needBody(name: "FLUX.2 Dev", bytes: 40.4e9, now: now)) as? [String: Any])
    #expect(body["bytes"] as? Int == 40_400_000_000)
    #expect(body["why"] as? String == "Arsenal FLUX.2 Dev")
    #expect(body["yield"] as? Bool == true)
    #expect((body["until"] as? NSNumber)?.doubleValue == Double(1_800_000_060), "a lease of 60 s, renewed while busy")
    #expect(body["pid"] as? Int == Int(getpid()))
    let start = try #require(HeimdallYield.processStart(getpid()))
    #expect((body["pid_start"] as? NSNumber)?.doubleValue == start, "Heimdall checks the writer is this very process")
    #expect(start <= Date().timeIntervalSince1970 && start > Date().timeIntervalSince1970 - 86_400 * 30)
    let yield = HeimdallYield(link: HeimdallLink(data: URL(fileURLWithPath: "/tmp/h")))
    #expect(yield.needFile(model: "black-forest-labs/FLUX.2 dev").lastPathComponent == "arsenal-black-forest-labs-FLUX.2-dev.json")
}

@Test func askingWritesTheNeedAndReleasingDeletesOnlyArsenalsFiles() throws {
    let link = HeimdallLink(data: FileManager.default.temporaryDirectory.appendingPathComponent("heimdall-\(UUID().uuidString)"))
    defer { try? FileManager.default.removeItem(at: link.data) }
    let yield = HeimdallYield(link: link)
    try yield.ask(model: "flux", name: "FLUX", bytes: 1e9)
    try FileManager.default.createDirectory(at: link.needs, withIntermediateDirectories: true)
    try Data(#"{"gb":8,"why":"Vella"}"#.utf8).write(to: link.needs.appendingPathComponent("vella.json"))
    #expect(FileManager.default.fileExists(atPath: yield.needFile(model: "flux").path))
    yield.release(model: "flux")
    #expect(!FileManager.default.fileExists(atPath: yield.needFile(model: "flux").path))
    try yield.ask(model: "a", name: "A", bytes: 1e9); try yield.ask(model: "b", name: "B", bytes: 1e9)
    yield.releaseAll()
    #expect(try FileManager.default.contentsOfDirectory(atPath: link.needs.path).count == 3, "a living Arsenal's asks stay")
    yield.releaseAll(alive: { _, _ in false })
    #expect(try FileManager.default.contentsOfDirectory(atPath: link.needs.path) == ["vella.json"], "another job's need is never touched")
}

@Test func anUnchangedAnswerThatNamesThisModelsFileIsCurrent() throws {
    let link = HeimdallLink(data: FileManager.default.temporaryDirectory.appendingPathComponent("heimdall-\(UUID().uuidString)"))
    defer { try? FileManager.default.removeItem(at: link.data) }
    try FileManager.default.createDirectory(at: link.compute, withIntermediateDirectories: true)
    let yield = HeimdallYield(link: link)
    // Written long before this ask (Heimdall rewrites only on a change), naming this model's file: an answer.
    try Data(#"{"version":1,"state":"yielding","asked_by":["Arsenal FLUX (arsenal-flux.json)"],"released":[],"keeps":[],"pid":1,"at":100.0}"#.utf8).write(to: link.yieldStatus)
    #expect(yield.status(model: "flux")?.state == "yielding")
    #expect(yield.status(model: "flux")?.at == .infinity)
    #expect(yield.status(model: "other")?.at == 100)
}

@Test func theWaitEndsWhenItFitsOrThereIsNothingMoreToWaitFor() {
    let asked = Date(timeIntervalSince1970: 1_000), t = asked.timeIntervalSince1970
    func step(_ fits: Bool, _ status: (String, Double)?, after: Double, yielded: Double? = nil) -> HeimdallYield.Step {
        HeimdallYield.step(
            fits: fits, status: status.map { (state: $0.0, at: $0.1) }, askedAt: asked, yieldedSince: yielded.map { asked.addingTimeInterval($0) },
            now: asked.addingTimeInterval(after))
    }
    #expect(step(true, nil, after: 0.25) == .fits)
    #expect(step(false, nil, after: 1) == .wait, "Heimdall reads its needs once a second")
    #expect(step(false, nil, after: 5) == .giveUp("Heimdall did not answer"))
    #expect(step(false, ("none", t + 1), after: 6) == .giveUp("Heimdall did not answer"))
    #expect(step(false, ("yielded", t - 600), after: 6) == .giveUp("Heimdall did not answer"), "an old answer is no answer")
    #expect(step(false, ("yielding", t + 1), after: 20) == .wait, "Jarvis finishes his line first")
    #expect(step(false, ("yielded", t + 2), after: 8, yielded: 2) == .wait, "memory comes back within seconds")
    #expect(step(false, ("yielded", t + 2), after: 12, yielded: 2) == .giveUp("Heimdall let go of Jarvis and its indexer, and it is still not enough"))
    #expect(step(false, ("yielding", t + 1), after: 45) == .giveUp("Heimdall did not free enough memory in 45 s"))
}

// The ask is a lease, renewed only while the model is busy, from a writer
// Heimdall can check is this very process.

@Test func theAskGoesOnOnlyWhileTheModelIsBusy() {
    #expect(HeimdallYield.renewal(waiting: true, loading: false, runs: 0) == .renew, "the Load waits for room")
    #expect(HeimdallYield.renewal(waiting: false, loading: true, runs: 0) == .renew, "the Load loads")
    #expect(HeimdallYield.renewal(waiting: false, loading: false, runs: 2) == .renew, "a run of it runs")
    #expect(HeimdallYield.renewal(waiting: false, loading: false, runs: 0) == .release, "loaded by hand and idle: no more ask")
    #expect(HeimdallYield.renewSeconds * 3 <= HeimdallYield.leaseSeconds, "two renewals may be late before the lease lapses")
    #expect(HeimdallYield.leaseSeconds < 90, "Heimdall counts an ask at most 90 s after its last write")
}

@Test func renewingRewritesTheLeaseAndKeepsTheAsk() throws {
    let link = HeimdallLink(data: FileManager.default.temporaryDirectory.appendingPathComponent("heimdall-\(UUID().uuidString)"))
    defer { try? FileManager.default.removeItem(at: link.data) }
    let yield = HeimdallYield(link: link), t = Date(timeIntervalSince1970: 1_800_000_000)
    #expect(try yield.renew(model: "flux", now: t) == false, "nothing asked: nothing to renew")
    try yield.ask(model: "flux", name: "FLUX.2 Dev", bytes: 40e9, now: t)
    #expect(try yield.renew(model: "flux", now: t.addingTimeInterval(20)) == true)
    let body = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: yield.needFile(model: "flux"))) as? [String: Any])
    #expect((body["until"] as? NSNumber)?.doubleValue == 1_800_000_080)
    #expect(body["bytes"] as? Int == 40_000_000_000)
    #expect(body["why"] as? String == "Arsenal FLUX.2 Dev")
    #expect(body["yield"] as? Bool == true)
    #expect(try FileManager.default.contentsOfDirectory(atPath: link.needs.path) == ["arsenal-flux.json"], "no temporary file left")
}

@Test func aWriterIsAliveOnlyWhileThatVeryProcessRuns() throws {
    let child = Process()
    child.executableURL = URL(fileURLWithPath: "/bin/sleep"); child.arguments = ["30"]
    try child.run()
    defer { if child.isRunning { child.terminate() } }
    let pid = child.processIdentifier
    let start = try #require(HeimdallYield.processStart(pid))
    #expect(HeimdallYield.writerAlive(pid, start))
    #expect(HeimdallYield.writerAlive(pid, nil), "an older file without a start: the pid decides")
    #expect(!HeimdallYield.writerAlive(pid, start - 3600), "the pid now belongs to another process")
    // A launch keeps a living writer's ask and deletes one whose pid was reused.
    let link = HeimdallLink(data: FileManager.default.temporaryDirectory.appendingPathComponent("heimdall-\(UUID().uuidString)"))
    defer { try? FileManager.default.removeItem(at: link.data) }
    try FileManager.default.createDirectory(at: link.needs, withIntermediateDirectories: true)
    func file(_ name: String, start: Double) throws {
        try Data(#"{"bytes":1,"why":"Arsenal X","yield":true,"until":4000000000,"pid":\#(pid),"pid_start":\#(start)}"#.utf8)
            .write(to: link.needs.appendingPathComponent(name))
    }
    try file("arsenal-live.json", start: start); try file("arsenal-reused.json", start: start - 3600)
    HeimdallYield(link: link).releaseAll()
    #expect(try FileManager.default.contentsOfDirectory(atPath: link.needs.path) == ["arsenal-live.json"])
    child.terminate(); child.waitUntilExit()
    #expect(!HeimdallYield.writerAlive(pid, start), "its writer exited")
    HeimdallYield(link: link).releaseAll()
    #expect(try FileManager.default.contentsOfDirectory(atPath: link.needs.path).isEmpty)
}
