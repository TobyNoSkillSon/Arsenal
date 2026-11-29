// SPDX-License-Identifier: MIT
import Foundation
import Testing
@testable import ArsenalCore

/// `ARSENAL_RERANK_PATH` in Arsenal's environment selects the reranker path; the scrubbed worker environment once
/// dropped it, so the documented switch never reached the worker. The fast path's A/B lab switches stay out.
@Test func rerankSwitchesReachTheWorkerEnvironment() {
    let parent = [
        "ARSENAL_RERANK_PATH": "fast", "ARSENAL_RERANK_BUDGET": "4096", "ARSENAL_RERANK_PREFIX": "0",
        "HOME": "/Users/test", "HF_TOKEN": "hf_secret", "PYTHONPATH": "/x", "ARSENAL_UNKNOWN": "1"
    ]
    let scrubbed = RunnerEnvironment.scrub(parent)
    #expect(scrubbed["ARSENAL_RERANK_PATH"] == "fast")
    #expect(scrubbed["ARSENAL_RERANK_BUDGET"] == nil)
    #expect(scrubbed["ARSENAL_RERANK_PREFIX"] == nil)
    // Still an exact allowlist: credentials, ambient Python configuration and unknown switches stay out.
    #expect(scrubbed["HF_TOKEN"] == nil)
    #expect(scrubbed["PYTHONPATH"] == nil)
    #expect(scrubbed["ARSENAL_UNKNOWN"] == nil)
    #expect(scrubbed["PATH"] == "/usr/bin:/bin:/usr/sbin:/sbin")
}

@Test func rerankSwitchUnsetStaysUnsetForTheWorker() {
    let scrubbed = RunnerEnvironment.scrub(["HOME": "/Users/test"])
    #expect(scrubbed["ARSENAL_RERANK_PATH"] == nil)
}

/// End to end through the spawn used for workers: the child process sees the switch.
@Test func spawnedChildSeesTheRerankSwitch() async throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent("arsenal-env-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let output = try await runBoundedCommand(
        URL(fileURLWithPath: "/usr/bin/printenv"), ["ARSENAL_RERANK_PATH"],
        environment: ["HOME": NSHomeDirectory(), "ARSENAL_RERANK_PATH": "fast"],
        log: directory.appendingPathComponent("child.log"), timeout: 10)
    #expect(output.trimmingCharacters(in: .whitespacesAndNewlines) == "fast")
}
