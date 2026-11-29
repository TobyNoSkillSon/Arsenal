// SPDX-License-Identifier: MIT
import Foundation
import os

/// Arsenal asks Heimdall for room (docs/HEIMDALL.md, "RAM yield"). When a Load does not fit under Arsenal's memory line,
/// Arsenal writes a need file with `"yield": true` in Heimdall's `memory-needs` folder; Heimdall unloads its Jarvis voice
/// (Drama 3) and its search indexer, never its listening models, and says so in `compute/yield.json`. Arsenal loads once
/// the model fits, and deletes the file when the model's job ends, the load fails or the model unloads; Heimdall then
/// reloads what it let go once memory is back.
public struct HeimdallYield: Sendable {
    public let link: HeimdallLink
    /// The longest Arsenal waits for the room (Jarvis finishes the line he is saying before he goes).
    public static let waitSeconds: Double = 45
    /// Without an answer in `yield.json` by then, Heimdall is not running (or too old): the Load is refused as before.
    public static let answerSeconds: Double = 5
    /// After Heimdall says it let everything go, the memory takes this long to come back at most.
    public static let settleSeconds: Double = 10
    public static let pollSeconds: Double = 0.25
    /// The ask is a lease: `until` this far ahead, rewritten every `renewSeconds` while the
    /// model's Load waits or loads or a run of it runs. Heimdall counts an ask at most 90 s after its last write, and
    /// only while this very process (pid and start time) lives, so a crashed or hung Arsenal holds Jarvis out no longer.
    public static let leaseSeconds: Double = 60
    public static let renewSeconds: Double = 20
    public init(link: HeimdallLink) { self.link = link }

    public func needFile(model: String) -> URL {
        let safe = String(model.map { $0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" || $0 == "." ? $0 : "-" }.prefix(96))
        return link.needs.appendingPathComponent("arsenal-\(safe).json")
    }
    /// The need file's body: bytes as Arsenal counts them, the model's name, the ask, and when it lapses by itself.
    public static func needBody(name: String, bytes: Double, now: Date, pid: Int32 = getpid()) -> Data {
        var object: [String: Any] = [
            "bytes": Int(max(0, bytes).rounded()), "why": "Arsenal \(name)", "yield": true, "until": now.timeIntervalSince1970 + leaseSeconds, "pid": Int(pid)
        ]
        if let start = processStart(pid) { object["pid_start"] = start }
        return (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])) ?? Data()
    }
    public func ask(model: String, name: String, bytes: Double, now: Date = Date()) throws {
        try FileManager.default.createDirectory(at: link.needs, withIntermediateDirectories: true)
        try write(Self.needBody(name: name, bytes: bytes, now: now), to: needFile(model: model))
    }
    /// The lease goes on: the same ask, `until` a lease ahead of `now`. False when there is no ask to renew.
    @discardableResult
    public func renew(model: String, now: Date = Date()) throws -> Bool {
        let url = needFile(model: model)
        guard let data = try? Data(contentsOf: url), let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let bytes = (object["bytes"] as? NSNumber)?.doubleValue, let why = object["why"] as? String
        else { return false }
        let name = why.hasPrefix("Arsenal ") ? String(why.dropFirst("Arsenal ".count)) : why
        try write(Self.needBody(name: name, bytes: bytes, now: now), to: url)
        return true
    }
    private func write(_ data: Data, to url: URL) throws {
        let tmp = url.appendingPathExtension("tmp")
        try data.write(to: tmp)
        guard rename(tmp.path, url.path) == 0 else { throw CocoaError(.fileWriteUnknown) }
    }

    public enum Renewal: Equatable, Sendable { case renew, release }
    /// At each renewal: the ask goes on while the model's Load waits for room or loads, or a run of it runs. A model that
    /// only sits loaded (a manual Load, a run that ended) asks no more: it is memory in use like any other, and
    /// Heimdall's normal line decides when Jarvis has room again.
    public static func renewal(waiting: Bool, loading: Bool, runs: Int) -> Renewal { waiting || loading || runs > 0 ? .renew : .release }

    /// When process `pid` started, in unix seconds (the kernel's `p_starttime`); nil when it cannot be read.
    public static func processStart(_ pid: Int32) -> Double? {
        guard pid > 0 else { return nil }
        var info = kinfo_proc(), size = MemoryLayout<kinfo_proc>.stride
        var mib: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, pid]
        guard sysctl(&mib, 4, &info, &size, nil, 0) == 0, size > 0, info.kp_proc.p_pid == pid else { return nil }
        let start = info.kp_proc.p_un.__p_starttime
        return Double(start.tv_sec) + Double(start.tv_usec) / 1e6
    }
    /// The writer of an ask still runs: its pid lives and, when the file names its start, started then (not a reused pid).
    public static let writerAlive: @Sendable (Int32, Double?) -> Bool = { pid, start in
        guard ComputeFlag.pidAlive(pid) else { return false }
        guard let start, let now = processStart(pid) else { return true }
        return abs(now - start) <= 1
    }
    public func release(model: String) { try? FileManager.default.removeItem(at: needFile(model: model)) }
    /// Need files a previous Arsenal left (it crashed or was killed mid-job): deleted at launch. Only files whose writer
    /// is gone: a command run beside the live app never takes away its asks.
    public func releaseAll(alive: (Int32, Double?) -> Bool = HeimdallYield.writerAlive) {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: link.needs.path)) ?? []
        for name in names where name.hasPrefix("arsenal-") && name.hasSuffix(".json") {
            let url = link.needs.appendingPathComponent(name)
            let object = (try? Data(contentsOf: url)).flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
            if let pid = (object?["pid"] as? NSNumber)?.int32Value, alive(pid, (object?["pid_start"] as? NSNumber)?.doubleValue) { continue }
            try? FileManager.default.removeItem(at: url)
        }
    }
    /// Heimdall's answer: `none`, `yielding` or `yielded`, and when it was written; nil when absent or unreadable.
    public func status(model: String) -> (state: String, at: Double)? {
        guard let data = try? Data(contentsOf: link.yieldStatus),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any], object["version"] as? Int == ComputeFlag.version,
            let state = object["state"] as? String, var at = (object["at"] as? NSNumber)?.doubleValue
        else { return nil }
        // Heimdall rewrites the file only on a change: an answer that already names this model's file is current.
        let file = needFile(model: model).lastPathComponent
        if state != "none", (object["asked_by"] as? [String] ?? []).contains(where: { $0.contains(file) }) { at = .infinity }
        return (state, at)
    }

    public enum Step: Equatable, Sendable { case fits, wait, giveUp(String) }
    /// One look while waiting: the model fits now; or Heimdall is still letting go; or there is nothing more to wait for.
    /// `askedAt` is when the need file was written; `yieldedSince` when `yielded` was first seen.
    public static func step(fits: Bool, status: (state: String, at: Double)?, askedAt: Date, yieldedSince: Date?, now: Date) -> Step {
        if fits { return .fits }
        let waited = now.timeIntervalSince(askedAt)
        if waited >= waitSeconds { return .giveUp("Heimdall did not free enough memory in \(Int(waitSeconds)) s") }
        let answered = status.map { $0.state != "none" && $0.at >= askedAt.timeIntervalSince1970 - 1 } ?? false
        if !answered && waited >= answerSeconds { return .giveUp("Heimdall did not answer") }
        if let yieldedSince, now.timeIntervalSince(yieldedSince) >= settleSeconds {
            return .giveUp("Heimdall let go of Jarvis and its indexer, and it is still not enough")
        }
        return .wait
    }
}

/// The service's side: Heimdall's folder (nil: none to ask) and the models whose Load holds an ask.
/// Made once per service: need files a previous Arsenal left (it crashed mid-job) are deleted then.
struct HeimdallYieldState: Sendable {
    var link: HeimdallLink?
    /// Each ask's folder, chosen when it was written: its renewals and release go there.
    var needs: [String: HeimdallLink] = [:]
    /// The Loads still waiting for room, and each ask's renewal (`RealModelsService.renewHeimdallNeed`).
    var waiting: Set<String> = []
    var renewals: [String: Task<Void, Never>] = [:]
    init(link: HeimdallLink? = HeimdallLink.forProcess()) {
        self.link = link
        for data in link?.candidates ?? [] { HeimdallYield(link: HeimdallLink(data: data)).releaseAll() }
    }
}

extension RealModelsService {
    /// `checkLoadMemory` after asking Heimdall for room; a refusal releases the ask.
    func checkLoadMemoryAskingHeimdall(_ model: ModelManifest, precision: String, releasingResident: Bool = false) async throws {
        await askHeimdallForRoom(model, precision: precision, releasingResident: releasingResident)
        do { try checkLoadMemory(model, precision: precision, releasingResident: releasingResident) } catch {
            releaseHeimdallNeed(model.id); throw error
        }
    }
    /// For queries that only ask whether a model could run (the menu, the API's pre-check): a memory refusal waits for the
    /// Load, which asks Heimdall, when Heimdall is there to ask. Never writes anything.
    func checkLoadMemoryUnlessHeimdallMayYield(_ model: ModelManifest, precision: String) throws {
        do { try checkLoadMemory(model, precision: precision) } catch let failure as WorkerFailure where failure.code == "insufficient_memory" {
            guard LoadMemoryContext.force || !(heimdallYield.link.map { FileManager.default.fileExists(atPath: $0.flag.path) } ?? false) else { return }
            throw failure
        }
    }
    /// An unload that left the model out of memory, outside a reload (which unloads the old copy before loading the new).
    func releaseHeimdallNeedAfterUnload(_ id: String) {
        guard residents[id] == nil, loadTasks[id] == nil, swapTasks[id] == nil, !reloading.contains(id) else { return }
        releaseHeimdallNeed(id)
    }
    func releaseHeimdallNeedIfIdle(_ id: String) { if pendingRuns[id, default: 0] == 0 { releaseHeimdallNeed(id) } }
    /// Before a Load that does not fit: ask Heimdall for room and wait for it (`HeimdallYield`). Returns at once when the
    /// model fits, the request says force, or there is no Heimdall; afterwards `checkLoadMemory` decides as always.
    func askHeimdallForRoom(_ model: ModelManifest, precision: String, releasingResident: Bool = false, requirement: LoadMemoryRequirement? = nil) async {
        guard !LoadMemoryContext.force, let link = heimdallYield.link?.resolved, link.present else { return }
        let first = loadMemoryAssessment(model, precision: precision, requirement: requirement, releasingResident: releasingResident)
        guard !first.fits, let needed = first.neededGB else { return }
        let yield = HeimdallYield(link: link), name = modelRows[model.id]?.name ?? model.name
        let log = Logger(subsystem: "com.arsenal.app", category: "memory")
        do { try yield.ask(model: model.id, name: name, bytes: needed * 1e9) } catch { return }
        heimdallYield.needs[model.id] = link; heimdallYield.waiting.insert(model.id); startHeimdallRenewal(model.id)
        defer { heimdallYield.waiting.remove(model.id) }
        log.notice("Asked Heimdall for room for \(model.id, privacy: .public): needs \(needed) GB, \(first.freeGB) GB free under the line.")
        let asked = Date()
        var yieldedSince: Date?
        while true {
            let now = Date(), status = yield.status(model: model.id)
            if status?.state == "yielded", status!.at >= asked.timeIntervalSince1970 - 1 { yieldedSince = yieldedSince ?? now }
            let fits = loadMemoryAssessment(model, precision: precision, requirement: requirement, releasingResident: releasingResident).fits
            switch HeimdallYield.step(fits: fits, status: status, askedAt: asked, yieldedSince: yieldedSince, now: now) {
            case .fits:
                log.notice("Heimdall made room for \(model.id, privacy: .public) in \(now.timeIntervalSince(asked)) s.")
                return
            case .giveUp(let why):
                log.notice("No room from Heimdall for \(model.id, privacy: .public): \(why, privacy: .public).")
                releaseHeimdallNeed(model.id)
                return
            case .wait:
                do { try await Task.sleep(for: .seconds(HeimdallYield.pollSeconds)) } catch {
                    releaseHeimdallNeed(model.id); return
                }
            }
        }
    }
    /// The model's job ended, its load failed or it unloaded: Heimdall may take its memory back.
    func releaseHeimdallNeed(_ id: String) {
        heimdallYield.renewals.removeValue(forKey: id)?.cancel()
        guard let link = heimdallYield.needs.removeValue(forKey: id) else { return }
        HeimdallYield(link: link).release(model: id)
    }
    /// The ask is a lease renewed every `renewSeconds` while the model is busy (`HeimdallYield.renewal`).
    func startHeimdallRenewal(_ id: String) {
        heimdallYield.renewals[id]?.cancel()
        heimdallYield.renewals[id] = Task { [weak self] in
            while true {
                do { try await Task.sleep(for: .seconds(HeimdallYield.renewSeconds)) } catch { return }
                guard let self, await self.renewHeimdallNeed(id) else { return }
            }
        }
    }
    /// One renewal: rewrite the ask while the model is busy, else release it. False when the renewals end.
    func renewHeimdallNeed(_ id: String) -> Bool {
        guard let link = heimdallYield.needs[id] else { return false }
        let loading = loadTasks[id] != nil || swapTasks[id] != nil || reloading.contains(id)
        switch HeimdallYield.renewal(waiting: heimdallYield.waiting.contains(id), loading: loading, runs: pendingRuns[id, default: 0]) {
        case .renew:
            if (try? HeimdallYield(link: link).renew(model: id)) == true { return true }
            releaseHeimdallNeed(id); return false
        case .release:
            releaseHeimdallNeed(id); return false
        }
    }
}
