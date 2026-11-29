// SPDX-License-Identifier: MIT
import Foundation
import ArsenalCore
import Testing
@testable import ArsenalBench

@Test(arguments: ["2026-10-08T10:00:00.500Z", "2026-10-08T09:00:01-01:00"])
func resultDatesParseFractionsAndOffsetsAndOrderNewestFirst(date: String) throws {
    let sample = ConditionSample(at: "2026-10-08T10:00:00Z", phase: "test", cpu: 0, gpu: 0, compositing: 0)
    var old = ResultsFile(
        model: "fixture", kind: "chat", chip: "m5-max", osBuild: "test", appBuild: "test", runner: "native", workerDigest: "fixture",
        precision: "bf16", mode: "exact", suite: .init(id: "old", sha256: "old"), profile: "full", stub: false, gatePassed: true,
        conditions: .init(locked: true, idle: [sample, sample, sample], run: [sample]), metrics: ["decode_tokens_per_s": 100], cases: [])
    old.date = "2026-10-08T10:00:00Z"
    var new = old; new.date = date
    #expect(try #require(new.recordedAt) > #require(old.recordedAt))
    #expect(ResultsFile.newestFirst(new, old) && !ResultsFile.newestFirst(old, new))
    #expect([old, new].sorted(by: ResultsFile.newestFirst).first?.date == date)
    var invalid = old; invalid.date = "invalid-date"
    #expect(invalid.recordedAt == nil)
}
