// SPDX-License-Identifier: MIT
import Foundation
import Darwin
import os

/// Where Heimdall's shared files live. `ARSENAL_HEIMDALL_DIR` names Heimdall's data folder (lab runs and tests); the
/// default is the installed Heimdall's, whichever edition it is: `Heimdall T3`, `Heimdall` or `Heimdall Alpha` in
/// Application Support (Arsenal 1.0.4 read only `Heimdall` while Heimdall T3 wrote its flag in `Heimdall T3`, so
/// Arsenal never paused for its speech). See docs/HEIMDALL.md.
public struct HeimdallLink: Sendable, Equatable {
    /// The data folders Heimdall may use, in order of preference.
    public let candidates: [URL]
    /// The Heimdall editions' data folder names in Application Support, the one that runs today first.
    public static let editions = ["Heimdall T3", "Heimdall", "Heimdall Alpha"]
    public init(data: URL) { candidates = [data] }
    public init(candidates: [URL]) { self.candidates = candidates.isEmpty ? [URL(fileURLWithPath: "/nonexistent")] : candidates }
    public init(environment: [String: String] = ProcessInfo.processInfo.environment) {
        if let dir = environment["ARSENAL_HEIMDALL_DIR"], !dir.isEmpty {
            candidates = [URL(fileURLWithPath: dir, isDirectory: true)]
        } else {
            let support = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support", isDirectory: true)
            candidates = Self.editions.map { support.appendingPathComponent($0, isDirectory: true) }
        }
    }
    /// This process's link, or nil: Heimdall is coordinated with only from the installed app (an `.app` bundle on the
    /// default support folder) or when `ARSENAL_HEIMDALL_DIR` names a lab Heimdall. Tests, tools and lab runs on an
    /// isolated `ARSENAL_SUPPORT_DIR` never read or write the real Heimdall's files.
    public static func forProcess(environment: [String: String] = ProcessInfo.processInfo.environment, bundlePath: String = Bundle.main.bundlePath) -> HeimdallLink? {
        if let dir = environment["ARSENAL_HEIMDALL_DIR"], !dir.isEmpty { return HeimdallLink(environment: environment) }
        guard bundlePath.hasSuffix(".app"), environment["ARSENAL_SUPPORT_DIR"] == nil else { return nil }
        return HeimdallLink(environment: environment)
    }
    /// The running Heimdall's data folder, chosen at each use (Heimdall may start after Arsenal): the candidate whose
    /// `compute/flag.json` was written last (a running Heimdall writes it at start and every 2 s while red), else the
    /// first that exists, else the first. A few stat calls, made only while a job runs or a Load asks.
    public var data: URL {
        guard candidates.count > 1 else { return candidates[0] }
        let fm = FileManager.default
        var best: (URL, Date)?
        for dir in candidates {
            let flag = dir.appendingPathComponent("compute/flag.json")
            if let at = (try? fm.attributesOfItem(atPath: flag.path))?[.modificationDate] as? Date, best.map({ at > $0.1 }) ?? true {
                best = (dir, at)
            }
        }
        if let best { return best.0 }
        return candidates.first { fm.fileExists(atPath: $0.path) } ?? candidates[0]
    }
    /// This link with the folder chosen now and kept: one exchange (an ask with its answer, renewal and release, or one
    /// look at the flag with its reply) stays in one folder when another edition starts meanwhile.
    public var resolved: HeimdallLink { HeimdallLink(data: data) }
    public var compute: URL { data.appendingPathComponent("compute", isDirectory: true) }
    public var flag: URL { compute.appendingPathComponent("flag.json") }
    public var yieldStatus: URL { compute.appendingPathComponent("yield.json") }
    public var ack: URL { compute.appendingPathComponent("arsenal.json") }
    public var needs: URL { data.appendingPathComponent("memory-needs", isDirectory: true) }
    /// Heimdall is installed here (its data folder exists).
    public var present: Bool { FileManager.default.fileExists(atPath: data.path) }
}

/// The red/green compute flag (contract v1, docs/HEIMDALL.md). While Heimdall
/// generates Jarvis's speech the flag is red and every Arsenal worker with a job running is paused; on green they go on
/// where they stopped. Nothing is cancelled and no memory is released.
///
/// The pause is a stop of the worker's process group (SIGSTOP, then SIGCONT on green): it covers every model and every
/// engine, native or wrapped, without a change inside any of them. The CPU stops issuing work at once; the GPU finishes
/// only the command buffers already committed, which is at most the step or chunk in flight. The flag is read every
/// `pollInterval` while any job runs, and not at all while none does.
public final class ComputeFlag: Sendable {
    public static let shared = ComputeFlag(link: HeimdallLink.forProcess())
    public static let version = 1
    /// How often the flag is read while a job runs: the pause comes within this, plus the GPU work already committed.
    public static let pollInterval: Duration = .milliseconds(50)
    /// The longest a red counts after its `since`, which Heimdall renews while its reply still makes audio.
    public static let maxRedSeconds: Double = 180

    /// Nil: no Heimdall to coordinate with; every job runs as if green.
    public let link: HeimdallLink?
    private let alive: @Sendable (Int32) -> Bool
    private let clock: @Sendable () -> Date
    private let interval: Duration
    struct Member: Sendable {
        let pause: @Sendable () -> Void
        let resume: @Sendable () -> Void
    }
    struct State: Sendable {
        var members: [UUID: Member] = [:]
        var red = false
        var seq: Int = 0
        var poller: Task<Void, Never>?
    }
    private let state = OSAllocatedUnfairLock(initialState: State())

    public init(
        link: HeimdallLink?, pollInterval: Duration = ComputeFlag.pollInterval,
        alive: @escaping @Sendable (Int32) -> Bool = ComputeFlag.pidAlive, clock: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.link = link; self.interval = pollInterval; self.alive = alive; self.clock = clock
    }

    // MARK: The reader's rule

    struct FlagFile: Decodable {
        let version: Int
        let state: String
        let seq: Int
        let pid: Int32
        let since: Double
        let expires: Double
    }
    /// Red only when the file is version 1, says red, has not expired, has lasted no longer than `maxRedSeconds`, and its
    /// writer is alive. Anything else, an absent or unreadable file included, is green: Arsenal never stops for a flag
    /// it cannot read. Mirrors Heimdall's `compute_flag::is_red` on the same fixtures.
    public static func isRed(_ data: Data?, now: Date, alive: (Int32) -> Bool) -> (red: Bool, seq: Int) {
        guard let data, let flag = try? JSONDecoder().decode(FlagFile.self, from: data) else { return (false, 0) }
        let t = now.timeIntervalSince1970
        let red = flag.version == version && flag.state == "red" && t < flag.expires && t - flag.since <= maxRedSeconds && alive(flag.pid)
        return (red, flag.seq)
    }
    public static let pidAlive: @Sendable (Int32) -> Bool = { pid in
        guard pid > 0 else { return false }
        return kill(pid, 0) == 0 || errno == EPERM
    }

    public var red: Bool { state.withLock { $0.red } }

    // MARK: Members

    /// A worker's job starts: it is paused at once while red, and from then on whenever red goes up.
    func join(_ token: UUID, pause: @escaping @Sendable () -> Void, resume: @escaping @Sendable () -> Void) {
        guard link != nil else { return }
        let (red, start) = state.withLock { s -> (Bool, Bool) in
            s.members[token] = Member(pause: pause, resume: resume)
            let start = s.poller == nil
            if start { s.poller = Task.detached { [weak self] in await self?.poll() } }
            return (s.red, start)
        }
        // The first job reads the flag itself before its worker runs far: a job that starts during red waits from its
        // first step.
        if start { tick() } else if red { pause() }
    }
    /// The worker has no job running any more (or exits). A paused worker that leaves is resumed by its owner.
    func leave(_ token: UUID) {
        let poller = state.withLock { s -> Task<Void, Never>? in
            s.members[token] = nil
            guard s.members.isEmpty else { return nil }
            defer { s.poller = nil; s.red = false }
            return s.poller
        }
        poller?.cancel()
    }
    public var memberCount: Int { state.withLock { $0.members.count } }

    private func poll() async {
        while !Task.isCancelled {
            do { try await Task.sleep(for: interval) } catch { return }
            guard state.withLock({ !$0.members.isEmpty }) else { return }
            tick()
        }
    }

    /// One read of the flag; on a change every member is paused or resumed, and Arsenal's acknowledgement is written.
    public func tick() {
        guard let link = link?.resolved else { return }
        // A file of a few hundred bytes, read 20 times a second only while a job runs.
        let now = clock()
        let read = Self.isRed(try? Data(contentsOf: link.flag), now: now, alive: alive)
        let (change, members) = state.withLock { s -> (Bool?, [Member]) in
            guard !s.members.isEmpty || s.poller != nil else { return (nil, []) }
            guard read.red != s.red else { return (nil, []) }
            s.red = read.red; s.seq = read.seq
            return (read.red, Array(s.members.values))
        }
        guard let change else { return }
        for member in members {
            if change { member.pause() } else { member.resume() }
        }
        writeAck(link, paused: change, seq: read.seq, workers: members.count, at: now)
        Logger(subsystem: "com.arsenal.app", category: "compute").notice(
            "Heimdall's flag is \(change ? "red" : "green", privacy: .public) (seq \(read.seq)): \(members.count) worker(s) \(change ? "paused" : "resumed", privacy: .public).")
    }

    struct Ack: Encodable {
        let version: Int
        let state: String
        let seq: Int
        let workers: Int
        let pid: Int32
        let at: Double
    }
    /// `compute/arsenal.json`: Arsenal's answer to the flag (paused or running, for which seq, when). Written only when
    /// Heimdall's compute folder exists.
    private func writeAck(_ link: HeimdallLink, paused: Bool, seq: Int, workers: Int, at: Date) {
        guard FileManager.default.fileExists(atPath: link.compute.path) else { return }
        let ack = Ack(version: Self.version, state: paused ? "paused" : "running", seq: seq, workers: workers, pid: getpid(), at: at.timeIntervalSince1970)
        guard let data = try? JSONEncoder().encode(ack) else { return }
        let tmp = link.compute.appendingPathComponent("arsenal.json.tmp\(getpid())")
        if (try? data.write(to: tmp)) != nil { _ = rename(tmp.path, link.ack.path) }
    }
}
