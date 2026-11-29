// SPDX-License-Identifier: MIT
// ModelPrecision's fast-path gate and switch (the shared optimized-path contract): no GPU, no model.
import Foundation
import ModelPrecision
import Testing

struct FastPathSwitchTests {
    struct Boom: Error {}

    @Test func offRunsStockOnly() throws {
        let s = FastPathSwitch(site: "t", environment: [:])
        var fastRuns = 0
        #expect(
            try s.run(
                fast: {
                    fastRuns += 1; return 1
                }, stock: { 2 }) == 2)
        #expect(fastRuns == 0)
    }

    @Test func throwingFastFallsBackAndStaysStock() throws {
        let s = FastPathSwitch(site: "t", environment: [:])
        s.set(.fast("admitted"))
        #expect(try s.run(fast: { () throws -> Int in throw Boom() }, stock: { 2 }) == 2)
        #expect(!s.enabled && s.wire["state"] == "stock")
        var fastRuns = 0
        #expect(
            try s.run(
                fast: {
                    fastRuns += 1; return 1
                }, stock: { 2 }) == 2)
        #expect(fastRuns == 0)
    }

    @Test func pipelineErrorsPassThrough() throws {
        let s = FastPathSwitch(site: "t", environment: [:])
        s.set(.fast("admitted"))
        var stockRuns = 0
        #expect(throws: Boom.self) {
            try s.run(
                fast: { () throws -> Int in throw Boom() },
                stock: {
                    stockRuns += 1; return 2
                }, fallbackOn: FastPathSwitch.isMLXError)
        }
        #expect(s.enabled && stockRuns == 0)
    }

    @Test func invalidStockKeepsTheFastPath() throws {
        let s = FastPathSwitch(site: "t", environment: [:])
        s.set(.fast("admitted"))
        let result = try s.run(fast: { Float.nan }, stock: { Float.infinity }, valid: { $0.isFinite })
        #expect(result == .infinity && s.enabled)
    }

    @Test func invalidResultFallsBack() throws {
        let s = FastPathSwitch(site: "t", environment: [:])
        s.set(.fast("admitted"))
        #expect(try s.run(fast: { Float.nan }, stock: { 1 }, valid: { $0.isFinite }) == 1)
        #expect(!s.enabled && s.reason.contains("non-finite"))
    }

    @Test func forcedFailureDrill() throws {
        let s = FastPathSwitch(site: "a.b", environment: ["ARSENAL_FASTPATH_FAIL": "x,a.b"])
        s.set(.fast("admitted"))
        #expect(try s.run(fast: { 1 }, stock: { 2 }) == 2)
        #expect(!s.enabled)
        #expect(throws: FastPathSwitch.ForcedFailure.self) { try s.checkArm { 1 } }
        let all = FastPathSwitch(site: "other", environment: ["ARSENAL_FASTPATH_FAIL": "all"])
        #expect(throws: FastPathSwitch.ForcedFailure.self) { try all.checkArm { 1 } }
        let none = FastPathSwitch(site: "other", environment: ["ARSENAL_FASTPATH_FAIL": "a.b"])
        #expect(try none.checkArm { 1 } == 1)
    }
}

struct FastPathGateTests {
    let host = FastPathGate.Host(gpuName: "Apple M5 Max", gpuArchitecture: "applegpu_g17s", osBuild: "26A1")

    @Test func differenceAndTolerance() {
        let stock: [Float] = [1, -2, 3, 4]
        #expect(FastPathDifference.of(fast: stock, stock: stock).passes(.bf16))
        let near = stock.map { $0 * 1.002 }
        #expect(FastPathDifference.of(fast: near, stock: stock).passes(.bf16))
        let far = stock.map { $0 * 1.1 }
        #expect(!FastPathDifference.of(fast: far, stock: stock).passes(.bf16))
        #expect(!FastPathDifference.of(fast: [1, .nan, 3, 4], stock: stock).passes(.bf16))
        #expect(!FastPathDifference.of(fast: [1, 2], stock: stock).passes(.bf16))
    }

    @Test func verdictsPersistAndFailuresAreSticky() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("fastpath-\(UUID())")
        defer { try? FileManager.default.removeItem(at: dir) }
        let gate = FastPathGate(family: "t", storage: dir, host: host)
        let key = gate.key(model: "m", precision: "bf16", revision: "r1", weights: nil)
        var checks = 0
        let failed = gate.verdict(
            key: key, model: "m",
            exact: {
                checks += 1; return (false, "token 3 differs")
            })
        #expect(!failed.isFast)
        #expect(FileManager.default.fileExists(atPath: dir.appendingPathComponent(key + ".json").path))
        // Sticky: a second Load reads the saved mismatch without checking again.
        let again = gate.verdict(
            key: key, model: "m",
            exact: {
                checks += 1; return (true, "same")
            })
        #expect(!again.isFast && checks == 1)
        // A garbled record never reads as a pass.
        let garbled = gate.key(model: "m", precision: "bf16", revision: "garbled", weights: nil)
        try Data("not json".utf8).write(to: dir.appendingPathComponent(garbled + ".json"))
        #expect(gate.saved(garbled)?.isFast == false)
        // A new revision, GPU or OS build is a new key.
        let other = FastPathGate(family: "t", storage: dir, host: .init(gpuName: "Apple M6", gpuArchitecture: "x", osBuild: "26A1"))
        #expect(key != gate.key(model: "m", precision: "bf16", revision: "r2", weights: nil))
        #expect(key != other.key(model: "m", precision: "bf16", revision: "r1", weights: nil))
        #expect(key != gate.key(model: "m", precision: "fp16", revision: "r1", weights: nil))
    }

    @Test func exactVerdicts() {
        let gate = FastPathGate(family: "t-\(UUID())", storage: nil, host: host)
        let key = gate.key(model: "m", precision: "fp16", revision: "r", weights: nil)
        #expect(gate.verdict(key: key, model: "m", exact: { (true, "24 tokens") }).isFast)
        let other = gate.key(model: "m", precision: "fp16", revision: "r2", weights: nil)
        #expect(!gate.verdict(key: other, model: "m", exact: { (false, "token 3 differs") }).isFast)
        let thrown = gate.key(model: "m", precision: "fp16", revision: "r3", weights: nil)
        #expect(!gate.verdict(key: thrown, model: "m", exact: { throw FastPathSwitchTests.Boom() }).isFast)
    }

    @Test func errorsAndDrillsAreNeverSaved() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("fastpath-\(UUID())")
        defer { try? FileManager.default.removeItem(at: dir) }
        let gate = FastPathGate(family: "t", storage: dir, host: .init(gpuName: "g-\(UUID())", gpuArchitecture: "x", osBuild: "x"))
        let drilled = gate.key(model: "m", precision: "fp16", revision: "drill", weights: nil)
        let forced = FastPathSwitch(site: "s", environment: ["ARSENAL_FASTPATH_FAIL": "s"])
        #expect(!gate.verdict(key: drilled, model: "m", exact: { (try forced.checkArm { true }, "drill") }).isFast)
        // The drill leaves nothing behind: the next check runs and passes.
        #expect(gate.saved(drilled) == nil)
        #expect(gate.verdict(key: drilled, model: "m", exact: { (true, "same") }).isFast)
        // Another error: remembered for this process, never written to disk.
        let errored = gate.key(model: "m", precision: "fp16", revision: "error", weights: nil)
        #expect(!gate.verdict(key: errored, model: "m", tolerance: .fp16) { throw FastPathSwitchTests.Boom() }.isFast)
        #expect(!FileManager.default.fileExists(atPath: dir.appendingPathComponent(errored + ".json").path))
        #expect(gate.saved(errored)?.isFast == false)
    }

    @Test func storageFollowsTheSupportDirectory() {
        let gate = FastPathGate(family: "flux", environment: ["ARSENAL_SUPPORT_DIR": "/tmp/arsenal-x"], host: host)
        #expect(gate.storage?.path == "/tmp/arsenal-x/FastPath/flux")
        #expect(FastPathGate(family: "flux", environment: [:], host: host).storage == nil)
        #expect(FastPathGate(family: "flux", environment: ["ARSENAL_SUPPORT_DIR": "relative"], host: host).storage == nil)
    }
}
