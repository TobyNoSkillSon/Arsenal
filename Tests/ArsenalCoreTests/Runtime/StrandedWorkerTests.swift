// SPDX-License-Identifier: MIT
// "A worker paused for Jarvis stays stopped forever if Arsenal dies while red is up"
// It does not, and these tests pin why. A worker runs in its own process group (`ChildProcess`: POSIX_SPAWN_SETPGROUP,
// every signal at its default). When Arsenal dies, the worker is handed to launchd, its group is orphaned, and the
// kernel sends a stopped orphaned group SIGHUP then SIGCONT (POSIX; XNU `orphanpg`). SIGHUP at its default ends the
// worker and frees its memory; a worker that ignored SIGHUP would still run on, read EOF and exit. Fakes on both
// sides: /bin/sh with job control stands in for Arsenal, /bin/sleep for the worker.
import Foundation
import Testing
import Darwin

/// Starts a fake Arsenal that spawns a fake worker in its own process group, stops the group as a red flag does,
/// prints the worker's pid and is then killed (a crash or force-quit). Returns the worker's pid.
private func strandWorker(ignoringHangup: Bool) throws -> pid_t {
    let shell = Process(), out = Pipe()
    shell.executableURL = URL(fileURLWithPath: "/bin/sh")
    let trap = ignoringHangup ? "trap '' HUP; " : ""
    shell.arguments = ["-c", "\(trap)set -m; /bin/sleep 60 >/dev/null 2>&1 & w=$!; kill -STOP -$w; echo $w; sleep 0.3; kill -KILL $$"]
    shell.standardOutput = out
    try shell.run()
    let line = String(decoding: out.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
    shell.waitUntilExit()
    #expect(shell.terminationReason == .uncaughtSignal, "the fake Arsenal crashed")
    return try #require(pid_t(line.trimmingCharacters(in: .whitespacesAndNewlines)))
}

private func state(_ pid: pid_t) -> (alive: Bool, stopped: Bool) {
    var info = kinfo_proc(), size = MemoryLayout<kinfo_proc>.stride
    var mib: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, pid]
    guard sysctl(&mib, 4, &info, &size, nil, 0) == 0, size > 0, info.kp_proc.p_pid == pid else { return (false, false) }
    // A zombie waiting for launchd to reap it holds no memory.
    if info.kp_proc.p_stat == SZOMB { return (false, false) }
    return (true, info.kp_proc.p_stat == SSTOP)
}

private func settle(_ pid: pid_t, until done: ((alive: Bool, stopped: Bool)) -> Bool) -> (alive: Bool, stopped: Bool) {
    let deadline = Date().addingTimeInterval(3)
    var now = state(pid)
    while !done(now) && Date() < deadline { usleep(20_000); now = state(pid) }
    return now
}

@Test func aWorkerPausedWhenArsenalCrashesIsNotLeftStopped() throws {
    let worker = try strandWorker(ignoringHangup: false)
    defer { kill(worker, SIGKILL) }
    #expect(settle(worker) { !$0.alive }.alive == false, "the orphaned worker got SIGHUP and ended, freeing its memory")
}

@Test func aWorkerThatIgnoresHangupIsContinuedNotLeftStopped() throws {
    let worker = try strandWorker(ignoringHangup: true)
    defer { kill(worker, SIGKILL) }
    let after = settle(worker) { !$0.stopped }
    #expect(after.alive && !after.stopped, "SIGCONT came with the SIGHUP: it runs on, reads EOF and exits")
}
