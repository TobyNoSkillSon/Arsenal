// SPDX-License-Identifier: MIT
import Foundation
import Darwin
import ArsenalWire

public struct WorkerLaunch: Sendable {
    public var executable: URL; public var arguments: [String]; public var kind: String; public var runner: String?; public var environment: [String: String]; public var log: URL
    public init(executable: URL, arguments: [String] = [], kind: String, runner: String? = nil, environment: [String: String] = ProcessInfo.processInfo.environment, log: URL) {
        self.executable = executable; self.arguments = arguments; self.kind = kind; self.runner = runner; self.environment = environment; self.log = log
    }
}
public typealias ProgressTransform = @Sendable (JSONObject) -> JSONObject

public actor WorkerProcess {
    public private(set) var hello: WorkerHello?
    public private(set) var memory = WorkerMemory()
    public private(set) var exited = false
    public private(set) var pid: Int32 = 0
    private nonisolated let telemetryPIDToken = UUID()
    private var child: ChildProcess?
    private var nextID = 1
    private var error: WorkerFailure?
    private var stopping = false
    private var reader: Task<Void, Never>?
    public private(set) var unexpectedExit = false
    public private(set) var successfulRequests = 0
    private(set) var componentCaptureRequests = 0
    private let cancellationGrace: Double
    private struct Pending {
        var reply: CheckedContinuation<JSONObject, any Error>?
        var progress: ProgressTransform?
        var sink: RunSink?
        var timer: Task<Void, Never>
        let stall: Double
        let generation: UUID
        let op: String
        /// The first-result deadline while no result has come yet (kept across a pause for Heimdall); nil after.
        var first: Double?
    }
    private var pending: [Int: Pending] = [:]
    private struct Delivery { let token: UUID; let task: Task<Void, Never>; let reply: CheckedContinuation<Void, any Error> }
    private var deliveries: [Int: Delivery] = [:]
    private struct ExitWaiter {
        let reply: CheckedContinuation<Void, Never>
        var timer: Task<Void, Never>?
    }
    private var exitWaiters: [UUID: ExitWaiter] = [:]
    private var streams: [UInt32: Int] = [:]
    private var statusDetailsSink: (@Sendable (JSONObject) async -> Void)?
    private var statusSink: (@Sendable (WorkerMemory) async -> Void)?
    /// Memory readings taken while a job runs (the supervisor's samples and a runner's `live` status events): they keep the
    /// figures current for Activity without the menu re-reading everything each second.
    private var liveSink: (@Sendable (WorkerMemory) async -> Void)?
    /// The footprint's high-water mark since the current job (or the last one) began: the memory sampler's readings and
    /// the kernel's own interval maximum, never MLX's peak counter (which also counts allocator memory the process does
    /// not hold: 41.2 GB against the kernel's 35.6 GB for one SeedVR2 clip).
    private var jobPeakBytes: UInt64 = 0
    /// True from a job's start, when the kernel's footprint interval was reset, until that job ends: only then does the
    /// interval maximum describe the job.
    private var kernelPeakWindow = false
    /// Requests that are not jobs (control, bookkeeping and lab captures): they neither open a peak window nor keep one open.
    static let controlOps: Set<String> = [
        "ping", "cancel", "status", "unload", "count_tokens", "voices", "list_voices", "delete_voice", "parameter_inventory", "parse_output", "selftest"
    ]
    static func isJob(_ op: String) -> Bool { !controlOps.contains(op) && !op.hasPrefix("measurement_") }
    /// What each pending request is expected to use (`WorkerMemoryCeiling`; requests without one get `defaultCeiling`),
    /// and the sampler that enforces the memory stops while any request runs.
    private var ceilings: [Int: WorkerMemoryCeiling] = [:]
    private var memoryWatch: Task<Void, Never>?
    /// Footprint sampling period while a request runs; nothing is sampled while idle. A runaway worker has grown
    /// about 1 GB/s, so half a second bounds the overshoot to about half a gigabyte for two syscalls per tick.
    private let memorySampleSeconds: Double
    public private(set) var memoryCeilingStops = 0
    private var memoryStop = false
    /// The Mac-wide stop this worker takes part in (`MacMemoryGuard.shared` outside tests).
    private let macMemory: MacMemoryGuard
    private nonisolated let memoryToken = UUID()
    private var defaultCeiling = WorkerMemoryCeiling.unmetered("the worker")
    // MARK: Heimdall's compute flag (docs/HEIMDALL.md)
    /// The flag this worker's jobs pause for (`ComputeFlag.shared` outside tests).
    private let computeFlag: ComputeFlag
    private nonisolated let computeToken = UUID()
    /// A job is running and the worker takes part in the flag.
    private var computeJoined = false
    /// Stopped (SIGSTOP) for a red flag now. Every deadline waits while it is.
    public private(set) var paused = false
    public private(set) var pauses = 0
    public init(cancellationGrace: Double = 2, memorySampleSeconds: Double = 0.5, macMemory: MacMemoryGuard = .shared, computeFlag: ComputeFlag = .shared) {
        self.cancellationGrace = max(0.01, cancellationGrace); self.memorySampleSeconds = max(0.01, memorySampleSeconds); self.macMemory = macMemory
        self.computeFlag = computeFlag
    }
    deinit { WorkerPIDRegistry.remove(telemetryPIDToken); macMemory.leave(memoryToken); computeFlag.leave(computeToken); child?.signal(SIGKILL) }
    public func start(
        _ launch: WorkerLaunch, handshakeTimeout: Double = 10, status: (@Sendable (WorkerMemory) async -> Void)? = nil,
        statusDetails: (@Sendable (JSONObject) async -> Void)? = nil,
        live: (@Sendable (WorkerMemory) async -> Void)? = nil
    ) async throws {
        guard child == nil else { throw WorkerFailure(code: "already_started", message: "Worker already started.") }
        let spawned = try ChildProcess(executable: launch.executable, arguments: launch.arguments, environment: RunnerEnvironment.scrub(launch.environment), log: launch.log)
        WorkerPIDRegistry.register(spawned.pid, token: telemetryPIDToken)
        child = spawned; pid = spawned.pid; statusSink = status; statusDetailsSink = statusDetails; liveSink = live
        defaultCeiling = .unmetered("the \(launch.kind) worker")
        reader = Task.detached { [weak self] in
            defer { spawned.finishOutput() }
            do {
                while let packet = try await spawned.readPacket() { try await self?.receive(packet.frame, rawJSON: packet.rawJSON, launch: launch) }
                await self?.connectionEnded()
            } catch {
                // Handshake/message validation can also fail after a well-framed packet.
                spawned.finishOutput()
                await self?.fail(WorkerFailure(code: "wire", message: "Worker sent an invalid frame."))
            }
        }
        Task.detached { [weak self] in
            let code = await spawned.awaitExitAsync(); await self?.didExit(code)
        }
        let deadline = Date().addingTimeInterval(handshakeTimeout)
        while hello == nil {
            if let error { throw error }
            if exited { throw WorkerFailure(code: "worker_exit", message: "Worker exited before hello.") }
            guard Date() < deadline else { await fail(WorkerFailure(code: "hello_timeout", message: "Worker did not send hello in time.")); throw self.error! }
            try await Task.sleep(for: .milliseconds(10))
        }
    }
    public func verifyOperations(_ operations: [String]) throws {
        guard let hello, Set(operations).isSubset(of: Set(hello.ops)) else { throw WorkerFailure(code: "handshake", message: "Worker hello omits declared operations.") }
    }
    public func request(
        op: String, params: JSONObject = [:], timeout: Double = 120, firstResponseTimeout: Double? = nil, progress: ProgressTransform? = nil, sink: RunSink? = nil,
        memoryCeiling: WorkerMemoryCeiling? = nil
    )
        async throws -> JSONObject
    {
        guard hello != nil, !exited, error == nil, let child else { throw error ?? WorkerFailure(code: "not_running", message: "Worker is not running.") }
        try Task.checkCancellation()
        let first = firstResponseTimeout ?? timeout
        guard timeout.isFinite, timeout > 0, first.isFinite, first > 0, pending.count < 64, nextID <= Int(Int32.max) else {
            throw WorkerFailure(code: "busy", message: "Runner request queue is full or its deadline is invalid.")
        }
        if op == "measurement_components" || op == "measurement_voice_patch" { componentCaptureRequests += 1 }
        let id = nextID; nextID += 1; let deadline = Date().addingTimeInterval(first)
        // A job arriving when none runs opens a new peak window, starting from what the worker holds now.
        if Self.isJob(op), !pending.values.contains(where: { Self.isJob($0.op) }) {
            kernelPeakWindow = WorkerMemoryCeiling.resetFootprintInterval(pid: pid)
            jobPeakBytes = WorkerMemoryCeiling.footprint(pid: pid); memory.jobPeakMB = Double(jobPeakBytes) / 1e6
            // The previous job's MLX peak does not describe this one; the runner's next reading brings this job's.
            memory.mlxPeakMB = nil; memory.liveFootprintMB = Double(jobPeakBytes) / 1e6
        }
        // Every request takes part in the Mac-wide stop; a ceiling adds the model's figures and its runaway backstop.
        ceilings[id] = memoryCeiling ?? defaultCeiling; watchMemory()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let generation = UUID()
                pending[id] = Pending(
                    reply: continuation, progress: progress, sink: sink, timer: deadlineTask(id, after: first, generation: generation), stall: timeout, generation: generation,
                    op: op, first: first)
                Task.detached { [weak self] in
                    do { try await processIO { try child.write(.json(WorkerRequest(id: id, op: op, params: params).json), deadline: deadline) } } catch {
                        await self?.fail(WorkerFailure(code: "write", message: "Worker request could not be written."))
                        return
                    }
                    // Written first, so a request is never stuck in a full pipe of a stopped worker.
                    if Self.isJob(op) { await self?.updateCompute() }
                }
            }
        } onCancel: {
            Task { await self.cancel(id) }
        }
    }
    private func deadlineTask(_ id: Int, after seconds: Double, generation: UUID) -> Task<Void, Never> {
        // Paused for Heimdall: no deadline runs; each is armed afresh on resume (`reconcileCompute`).
        if paused { return Task {} }
        return Task { [weak self] in do { try await Task.sleep(for: .seconds(seconds)); await self?.timeout(id, generation: generation) } catch {} }
    }
    private func refresh(_ id: Int) {
        guard var p = pending[id], p.reply != nil else { return }
        p.timer.cancel()
        let generation = UUID()
        p = Pending(
            reply: p.reply, progress: p.progress, sink: p.sink, timer: deadlineTask(id, after: p.stall, generation: generation), stall: p.stall, generation: generation, op: p.op)
        pending[id] = p
    }
    private func cancel(_ id: Int, reason: any Error = CancellationError()) async {
        guard var p = pending[id], let reply = p.reply else { return }
        p.timer.cancel(); p.reply = nil; p.sink = nil
        stopDelivery(id)
        let generation = UUID()
        pending[id] = Pending(
            reply: nil, progress: nil, sink: nil, timer: deadlineTask(id, after: cancellationGrace, generation: generation), stall: p.stall, generation: generation, op: p.op)
        reply.resume(throwing: reason)
        // A cancelled job must be able to read its cancel and stop: it runs to its end whatever Heimdall's flag says.
        exemptFromCompute()
        // A cancel acknowledgement is NOT the target's terminal frame. Its drain record remains armed.
        if !stopping && !exited {
            Task { [weak self] in _ = try? await self?.request(op: "cancel", params: ["target": .number(Double(id))], timeout: self?.cancellationGrace ?? 2) }
        }
    }
    private func timeout(_ id: Int, generation: UUID) async {
        guard let p = pending[id], p.generation == generation else { return }
        if p.reply == nil || p.op == "cancel" || p.op == "unload" {
            await fail(WorkerFailure(code: "cancel_timeout", message: "Worker did not finish cancellation in time."))
        } else {
            await cancel(id, reason: WorkerFailure(code: "timeout", message: "Worker request stalled."))
        }
    }
    private func stopDelivery(_ id: Int) {
        guard let delivery = deliveries.removeValue(forKey: id) else { return }
        delivery.task.cancel(); delivery.reply.resume(throwing: CancellationError())
    }
    private func finishDelivery(_ id: Int, token: UUID, error: (any Error)?) {
        guard let delivery = deliveries[id], delivery.token == token else { return }
        deliveries[id] = nil
        if let error { delivery.reply.resume(throwing: error) } else { delivery.reply.resume() }
    }
    private func deliver(_ frame: WireFrame, id: Int) async {
        // Admission/prefill progress is not a first generated result. Keep the longer first-result deadline armed.
        let awaitingFirstResult: Bool
        if case .json(let event) = frame, event["event"]?.string == "progress" {
            awaitingFirstResult = ["queued", "loading", "prefill"].contains(event["phase"]?.string ?? "")
        } else {
            awaitingFirstResult = false
        }
        if !awaitingFirstResult { refresh(id) }
        var delivered = frame
        if case .json(let event) = frame, event["event"]?.string == "progress", let progress = pending[id]?.progress { delivered = .json(progress(event)) }
        guard let sink = pending[id]?.sink else { return }
        let sinkFrame = delivered
        do {
            try await withCheckedThrowingContinuation { (reply: CheckedContinuation<Void, any Error>) in
                let token = UUID()
                let task = Task { [weak self] in
                    do { try await sink(sinkFrame); await self?.finishDelivery(id, token: token, error: nil) } catch { await self?.finishDelivery(id, token: token, error: error) }
                }
                deliveries[id] = Delivery(token: token, task: task, reply: reply)
            }
        } catch { await cancel(id, reason: error) }
    }
    private func receive(_ frame: WireFrame, rawJSON: Data?, launch: WorkerLaunch) async throws {
        if hello == nil {
            guard case .json(let object) = frame else { throw WireError.invalidHandshake }
            let h = try JSONDecoder().decode(WorkerHello.self, from: WireJSON.encode(object)); try h.validate(kind: launch.kind, runner: launch.runner)
            guard h.pid == Int(pid) else { throw WireError.invalidHandshake }; hello = h; return
        }
        switch frame {
        case .json(let object):
            if object["event"]?.string == "status", object["id"] == nil {
                if let m = object["memory"]?.object {
                    var reported = try JSONDecoder().decode(WorkerMemory.self, from: WireJSON.encode(m))
                    // The job's peak is the supervisor's measurement; a runner's reading can only raise it.
                    jobPeakBytes = max(jobPeakBytes, UInt64(max(0, reported.footprintMB) * 1e6))
                    raiseJobPeakFromKernel()
                    reported.jobPeakMB = jobPeakBytes > 0 ? Double(jobPeakBytes) / 1e6 : nil
                    // The runner's reading is the newest: its footprint and MLX parts belong to one moment.
                    reported.liveFootprintMB = nil
                    memory = reported
                    if object["live"]?.bool == true { await liveSink?(memory) } else { await statusSink?(memory) }
                }
                await statusDetailsSink?(object); return
            }
            guard let value = object["id"]?.number, value.isFinite, value >= 1, value <= Double(Int32.max), value.rounded() == value else { throw WireError.malformedFrame }
            let id = Int(value); guard let p = pending[id] else { if object["event"] == nil { streams = streams.filter { $0.value != id } }; return }
            if object["event"]?.string == "progress" {
                for key in ["label", "unit"] where object[key] != nil {
                    guard let text = object[key]?.string, text.count <= 128 else { throw WireError.malformedFrame }
                }
            }
            if object["event"] != nil {
                if let stream = object["stream"]?.number, stream >= 0, stream <= Double(UInt32.max), stream.rounded() == stream { streams[UInt32(stream)] = id }
                await deliver(frame, id: id)
            } else {
                pending[id] = nil; ceilings[id] = nil; p.timer.cancel(); streams = streams.filter { $0.value != id }
                if Self.isJob(p.op) { updateCompute() }
                if Self.isJob(p.op), !pending.values.contains(where: { Self.isJob($0.op) }) {
                    // The last job ended: its peak takes the kernel's final maximum, and the window closes, so later
                    // bookkeeping cannot raise it from the kernel.
                    let before = jobPeakBytes
                    raiseJobPeakFromKernel(); kernelPeakWindow = false
                    if jobPeakBytes > before { memory.jobPeakMB = Double(jobPeakBytes) / 1e6; await liveSink?(memory) }
                }
                guard let reply = p.reply else { return }
                if object["ok"]?.bool == true {
                    if !["cancel", "unload"].contains(p.op) { successfulRequests += 1 }
                    var result = object
                    if launch.kind == "decisions", let rawJSON {
                        result["_raw_frame"] = .string(String(decoding: rawJSON, as: UTF8.self))
                        result["_raw_body"] = .string(String(decoding: try RawJSONObject.removing(["id", "ok", "timing"], from: rawJSON), as: UTF8.self))
                    }
                    reply.resume(returning: result)
                } else {
                    let details = object["error"]?.object ?? [:]
                    let rawError = try rawJSON.flatMap { try RawJSONObject.member("error", from: $0) }
                    let rawBody = try rawError.flatMap { try RawJSONObject.member("body", from: $0) }.map { String(decoding: $0, as: UTF8.self) }
                    reply.resume(
                        throwing: WorkerFailure(
                            code: details["code"]?.string ?? "worker", message: details["message"]?.string ?? "Worker request failed.", details: details, rawBody: rawBody,
                            rawFrame: rawJSON.map { String(decoding: $0, as: UTF8.self) }))
                }
            }
        case .binary(let stream, _): guard let id = streams[stream] else { throw WireError.malformedFrame }; if pending[id] != nil { await deliver(frame, id: id) }
        }
    }
    private func connectionEnded() async {
        // A memory-ceiling stop fails its requests itself, once the worker has exited.
        if memoryStop { return }
        if !pending.isEmpty {
            let cancelling = pending.values.contains { $0.reply == nil }
            await fail(WorkerFailure(code: cancelling ? "cancelled_exit" : "worker_exit", message: "Worker connection closed."))
        }
    }
    private func didExit(_ code: Int32) async {
        WorkerPIDRegistry.remove(telemetryPIDToken)
        // A memory stop leaves the Mac-wide guard itself, after failing its requests.
        if !memoryStop { endMemoryWatch() }
        unexpectedExit =
            unexpectedExit
            || (!stopping && !["timeout", "cancel_timeout", "cancelled_exit", "write", "memory"].contains(error?.code ?? "") && !pending.values.contains(where: { $0.reply == nil })
                && code != 0)
        exited = true; memory = WorkerMemory(); jobPeakBytes = 0; kernelPeakWindow = false
        computeFlag.leave(computeToken); computeJoined = false; paused = false
        for id in Array(exitWaiters.keys) { finishExitWait(id) }
        await statusSink?(memory)
    }
    private func failPending(_ failure: WorkerFailure) {
        let jobs = pending; pending.removeAll(); ceilings.removeAll(); streams.removeAll(); for id in Array(deliveries.keys) { stopDelivery(id) }
        for p in jobs.values { p.timer.cancel(); p.reply?.resume(throwing: failure) }
        updateCompute()
    }
    private func fail(_ failure: WorkerFailure) async {
        if error == nil { error = failure }; if ["wire", "worker_exit"].contains(error?.code ?? "") && !stopping { unexpectedExit = true }
        failPending(error ?? failure); await terminate()
    }
    /// Raises the job's peak to the kernel's interval maximum while the job's window is open: the most the worker held,
    /// including any spike between two half-second samples.
    private func raiseJobPeakFromKernel() {
        guard kernelPeakWindow else { return }
        jobPeakBytes = max(jobPeakBytes, WorkerMemoryCeiling.intervalMaxFootprint(pid: pid))
    }
    /// One sampler per worker, alive only while a request is pending. It joins the Mac-wide guard with the footprint
    /// the worker had when the first of its current requests began.
    private func watchMemory() {
        guard memoryWatch == nil, !exited, !memoryStop else { return }
        let seconds = memorySampleSeconds
        macMemory.join(memoryToken, ceiling: combinedCeiling(), startBytes: WorkerMemoryCeiling.footprint(pid: pid)) { [weak self] failure in
            Task { await self?.stopForMemory(failure) }
        }
        memoryWatch = Task { [weak self] in
            while true {
                do { try await Task.sleep(for: .seconds(seconds)) } catch { return }
                guard let self, await self.checkMemoryCeiling() else { return }
            }
        }
    }
    private func endMemoryWatch() {
        memoryWatch?.cancel(); memoryWatch = nil
        macMemory.leave(memoryToken)
    }
    /// The figures the Mac-wide guard ranks this worker by: the largest expected peak of its pending requests, and Load
    /// Anyway only when every pending request belongs to a forced resident.
    private func combinedCeiling() -> WorkerMemoryCeiling {
        let all = Array(ceilings.values)
        guard var combined = all.max(by: { ($0.expectedMB ?? -1) < ($1.expectedMB ?? -1) }) else { return defaultCeiling }
        combined.forced = all.allSatisfy(\.forced)
        return combined
    }
    /// False ends the sampler: no request is pending, or the worker was stopped.
    private func checkMemoryCeiling() async -> Bool {
        ceilings = ceilings.filter { pending[$0.key]?.reply != nil }
        guard !ceilings.isEmpty, !exited, !stopping, !memoryStop, error == nil, child != nil else {
            if !memoryStop { endMemoryWatch() } else { memoryWatch = nil }
            return false
        }
        let footprint = WorkerMemoryCeiling.footprint(pid: pid)
        if pending.values.contains(where: { Self.isJob($0.op) }) {
            jobPeakBytes = max(jobPeakBytes, footprint); raiseJobPeakFromKernel()
            // Kept apart from the runner's reading, whose footprint and MLX parts were taken together.
            memory.liveFootprintMB = Double(footprint) / 1e6; memory.jobPeakMB = Double(jobPeakBytes) / 1e6
            await liveSink?(memory)
        }
        // The runaway backstop: the lowest bound among the pending requests that have one.
        if let (ceiling, limit) = ceilings.values.compactMap({ c in c.runawayLimitBytes.map { (c, $0) } }).min(by: { $0.1 < $1.1 }), footprint > limit {
            await stopForMemory(ceiling.runawayFailure(footprintBytes: footprint, limitBytes: limit))
            return false
        }
        if let failure = macMemory.check(memoryToken, ceiling: combinedCeiling(), footprintBytes: footprint) {
            await stopForMemory(failure)
            return false
        }
        return true
    }
    /// A runaway gains nothing from a cooperative exit: kill it at once, wait until it has exited, and only then fail
    /// its requests, so a caller that sees the error also sees the worker stopped (never a stopped worker that still
    /// looks loaded). The error is recorded first: the exit is deliberate, not a crash.
    private func stopForMemory(_ failure: WorkerFailure) async {
        // A stop already under way leaves the guard itself once the worker has exited.
        guard !memoryStop else { return }
        guard !exited, !stopping, error == nil, let child else {
            // Already gone or stopping for another reason: nothing of this worker's is left for the guard to wait on.
            macMemory.leave(memoryToken); return
        }
        memoryWatch?.cancel(); memoryWatch = nil; memoryCeilingStops += 1
        error = failure; memoryStop = true
        // The outcome is the memory error: no stall deadline may answer first while the kill completes.
        for p in pending.values { p.timer.cancel() }
        child.signal(SIGKILL)
        // SIGKILL cannot be ignored; a reaper starved on a loaded Mac only delays this (seen past 2 s in tests).
        await waitExit()
        failPending(failure)
        await terminate()
        macMemory.leave(memoryToken)
    }
    public func unload(grace: Double = 1) async {
        if stopping { await waitExit(); return }; stopping = true
        exemptFromCompute()
        if !exited && error == nil { _ = try? await request(op: "unload", timeout: grace) }
        await terminate(grace: grace)
        await reader?.value
        await child?.finishReaders()
    }
    private func terminate(grace: Double = 0.2) async {
        guard let child else { return }
        // A stopped worker cannot see EOF or act on SIGTERM.
        exemptFromCompute()
        Task.detached { _ = try? await processIO { child.closeInput() } }
        if !exited { await waitExit(timeout: grace) }
        if !exited { child.signal(SIGTERM); await waitExit(timeout: grace) }
        if !exited { child.signal(SIGKILL) }
        await waitExit()
    }
    private func waitExit(timeout: Double? = nil) async {
        guard child != nil && !exited else { return }
        let id = UUID()
        // Cleanup often runs in a cancelled deadline task. A cancelled sleep immediately throws and would spin;
        // process-exit continuations suspend regardless of the caller's cancellation state.
        await withCheckedContinuation { reply in
            exitWaiters[id] = ExitWaiter(reply: reply)
            if let timeout {
                exitWaiters[id]?.timer = Task.detached { [weak self] in
                    do { try await Task.sleep(for: .seconds(max(0, timeout))); await self?.finishExitWait(id) } catch {}
                }
            }
        }
    }
    // MARK: Heimdall's compute flag

    /// Joins the flag while a job is running (and not exempt), leaves it when none is; then reconciles.
    private func updateCompute() {
        let running = !exited && !stopping && error == nil && child != nil && pending.values.contains { Self.isJob($0.op) && $0.reply != nil }
        // A cancelled job still draining must read its cancel and stop: the worker runs whatever the flag says.
        let draining = pending.values.contains { Self.isJob($0.op) && $0.reply == nil }
        let want = running && !draining
        if want && !computeJoined {
            computeJoined = true
            // Signals are sent at once from the flag's thread; the actor's bookkeeping follows (`reconcileCompute`).
            let child = child
            computeFlag.join(
                computeToken,
                pause: { [weak self] in
                    child?.signal(SIGSTOP); Task { await self?.reconcileCompute() }
                },
                resume: { [weak self] in
                    child?.signal(SIGCONT); Task { await self?.reconcileCompute() }
                })
        } else if !want && computeJoined {
            computeJoined = false
            computeFlag.leave(computeToken)
        }
        reconcileCompute()
    }
    /// Cancel, unload and terminate: `updateCompute` sees the drain or the stop and lets the worker run.
    private func exemptFromCompute() { updateCompute() }
    /// Brings `paused`, the process and the deadlines in line with the flag: whatever order the flag's callbacks
    /// arrived in, the last reconcile leaves the worker stopped exactly when it is joined and the flag is red.
    private func reconcileCompute() {
        let shouldPause = computeJoined && computeFlag.red && !exited
        if shouldPause {
            child?.signal(SIGSTOP)
            guard !paused else { return }
            paused = true; pauses += 1
            for p in pending.values { p.timer.cancel() }
        } else {
            if !exited { child?.signal(SIGCONT) }
            guard paused else { return }
            paused = false
            // Each running request's deadline starts again; cancellation drains get their grace again.
            for (id, p) in pending {
                if let first = p.first, p.reply != nil {
                    // Still before its first result (queued, loading, prefill): the longer deadline again.
                    let generation = UUID()
                    pending[id] = Pending(
                        reply: p.reply, progress: p.progress, sink: p.sink, timer: deadlineTask(id, after: first, generation: generation), stall: p.stall,
                        generation: generation, op: p.op, first: first)
                } else if p.reply != nil {
                    refresh(id)
                } else {
                    let generation = UUID()
                    pending[id] = Pending(
                        reply: nil, progress: nil, sink: nil, timer: deadlineTask(id, after: cancellationGrace, generation: generation), stall: p.stall,
                        generation: generation, op: p.op)
                }
            }
        }
    }
    private func finishExitWait(_ id: UUID) {
        guard let waiter = exitWaiters.removeValue(forKey: id) else { return }
        waiter.timer?.cancel(); waiter.reply.resume()
    }
}
