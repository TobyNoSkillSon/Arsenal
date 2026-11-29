// SPDX-License-Identifier: MIT
import Foundation
import ArsenalCore
import Testing
@testable import ArsenalBench

/// CPU-only harness checks on the stub service: the four frozen suites, idle and during-run contamination, quick-check
/// labelling, badges and the result and research-log validators.
struct BenchmarkHarnessTests {
    let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    let output = FileManager.default.temporaryDirectory.appendingPathComponent("arsenal-bench-tests-" + UUID().uuidString)

    func harness(_ service: StubModelsService, probe: ConditionProbe? = nil) -> BenchmarkHarness {
        BenchmarkHarness(service: service, configuration: .init(repository: repository, outputDirectory: output, stub: true), probe: probe)
    }
    func stub(_ ids: [String]) async throws -> StubModelsService {
        let service = StubModelsService()
        for id in ids { try await service.get(id: id, precision: "bf16") }
        return service
    }

    @Test func everyStubSuiteRunsAndNeverQualifiesAsMeasured() async throws {
        defer { try? FileManager.default.removeItem(at: output) }
        let kinds = ["voices", "decisions", "images", "chat"]
        let service = try await stub(kinds.map { "stub-\($0)" })
        for kind in kinds {
            let result = try await harness(service).run(.init(id: "stub-\(kind)"))
            _ = try ResultValidation.validate(data: JSONEncoder().encode(result))
            #expect(result.stub && !result.eligibleMeasurement && result.cases.count >= 2, "\(kind)")
            #expect(MeasurementBadge.derive(results: [result], chip: result.chip) == .unverified, "\(kind)")
        }
    }

    @Test func contendedIdleRefusesAMeasurementButNotAQuickCheck() async throws {
        defer { try? FileManager.default.removeItem(at: output) }
        let service = try await stub(["stub-voices"])
        let loaded = ConditionProbe { phase in ConditionSample(at: "test", phase: phase, cpu: 251, gpu: 0, compositing: 0) }
        await #expect(throws: BenchmarkError.self) { try await harness(service, probe: loaded).run(.init(id: "stub-voices")) }
        let quick = try await harness(service, probe: loaded).run(.init(id: "stub-voices", quickCheck: true))
        #expect(quick.conditions.contended && quick.conditions.idle_samples.count == 3 && quick.cases.count == 2)
        #expect(!quick.conditions.measurement_lock)
    }

    /// The harness takes no measurement lock of its own, so even a full (non-quick, non-stub) run never claims one.
    @Test func aFullRunNeverClaimsAMeasurementLock() async throws {
        defer { try? FileManager.default.removeItem(at: output) }
        let service = try await stub(["stub-voices"])
        let configuration = BenchmarkConfiguration(repository: repository, outputDirectory: output, workerURL: URL(fileURLWithPath: #filePath))
        let quiet = ConditionProbe { phase in ConditionSample(at: "test", phase: phase, cpu: 0, gpu: 0, compositing: 0) }
        let full = BenchmarkHarness(service: service, configuration: configuration, probe: quiet)
        #expect(try await full.run(.init(id: "stub-voices")).conditions.measurement_lock == false)
    }

    @Test func gpuUseDuringTheRunIsFlagged() async throws {
        defer { try? FileManager.default.removeItem(at: output) }
        let service = try await stub(["stub-voices"])
        let duringLoad = ConditionProbe { phase in ConditionSample(at: "test", phase: phase, cpu: 0, gpu: phase == "run" ? 11 : 0, compositing: 0) }
        #expect(try await harness(service, probe: duringLoad).run(.init(id: "stub-voices")).conditions.contaminated)
    }

    @Test func badgesAndLabelsFollowTheConditions() async throws {
        defer { try? FileManager.default.removeItem(at: output) }
        let service = try await stub(["stub-voices"])
        var valid = try await harness(service).run(.init(id: "stub-voices"))
        valid.stub = false; valid.gate_passed = true; valid.conditions.measurement_lock = true
        #expect(MeasurementBadge.derive(results: [valid], chip: valid.chip) == .measured)
        #expect(MeasurementBadge.derive(results: [valid], chip: "other-chip") == .anotherChip)
        var quick = valid; quick.conditions.measurement_lock = false
        #expect(quick.verificationLabel == "quick check" && !quick.eligibleMeasurement)
        #expect(MeasurementBadge.derive(results: [quick], chip: quick.chip) == .unverified)
        var corrupt = valid; corrupt.conditions.idle_samples[0].other_cpu_pct = 300
        #expect(throws: BenchmarkError.self) { try ResultValidation.validate(data: JSONEncoder().encode(corrupt)) }
    }

    @Test func researchLogsNeedFrontMatterVerdictAndNarrative() throws {
        let toml =
            "+++\nhypothesis = \"Test\"\nchange = \"Test\"\nmeasurement = \"CPU only\"\nverdict = \"inconclusive\"\nnumbers = { runs = 0 }\nlinks = []\n+++\nNo real measurements.\n"
        try ResearchLogValidation.validate(markdown: toml)
        let yaml = "---\nhypothesis: Test\nchange: Test\nmeasurement: CPU only\nverdict: inconclusive\nnumbers: No real runs\nlinks: [\"evidence.txt\"]\n---\nEvidence.\n"
        try ResearchLogValidation.validate(markdown: yaml)
        #expect(throws: BenchmarkError.self) { try ResearchLogValidation.validate(markdown: "No header") }
    }
}
