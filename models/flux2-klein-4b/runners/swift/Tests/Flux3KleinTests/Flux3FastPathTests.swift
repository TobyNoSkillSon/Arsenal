// SPDX-License-Identifier: MIT
// The optimized transformer path (fused element-wise graphs) on the tiny checkpoint: same velocity as stock, admitted
// by its gate, and a forced failure (ARSENAL_FASTPATH_FAIL) falls back to stock in the check and while serving.
import Foundation
import MLX
import ModelPrecision
import Testing
@testable import Flux3Klein

@Suite(.serialized) struct Flux3FastPathTests {
    func pipeline() throws -> (Flux3Pipeline, Tiny) {
        let tiny = try Tiny()
        return (Flux3Pipeline(transformer: tiny.transformer, textEncoder: tiny.text, tokenizer: nil, encoder: tiny.encoder, decoder: tiny.decoder), tiny)
    }

    @Test(.heavy) func fastVelocityMatchesStock() throws {
        let (p, tiny) = try pipeline()
        let args = (x: tiny["noise_seed7_64"], text: tiny["te_embeds"], t: tiny["t"], next: tiny["t_next"])
        for cond in [nil, tiny["cond_tokens"]] as [MLXArray?] {
            let rope =
                cond == nil
                ? Flux3RopeTables(image: Flux3Positions.imageIDs(gridH: 4, gridW: 4), cond: [], text: Flux3Prompt.textIDs(80), config: p.transformer.config, dtype: .bfloat16)
                : tiny.rope
            let stock = p.transformer(args.x, text: args.text, cond: cond, t: args.t, next: args.next, rope: rope)
            let fast = p.transformer(args.x, text: args.text, cond: cond, t: args.t, next: args.next, rope: rope, fast: p.fastOps)
            let d = FastPathDifference.of(fast: fast, stock: stock)
            #expect(d.passes(.bf16), "\(d)")
        }
    }

    @Test(.heavy) func gateAdmitsAndForcedFailureFallsBack() throws {
        let (p, _) = try pipeline()
        let gate = FastPathGate(family: "flux-test", storage: nil, host: .init(gpuName: "test-\(UUID())", gpuArchitecture: "x", osBuild: "x"))
        #expect(p.qualifyFastPath(gate: gate, model: "tiny", weights: nil).isFast)
        #expect(p.fastPath.enabled)
        #expect(!p.qualifyFastPath(enabled: false, model: "tiny", weights: nil).isFast)

        // Forced failure: the check rejects it, and a switch that was on falls back to stock while serving.
        let forced = FastPathSwitch(site: "flux3.transformer", environment: ["ARSENAL_FASTPATH_FAIL": "flux3.transformer"])
        forced.set(.fast("test"))
        var stockRuns = 0
        let value = try forced.run(
            fast: { 1 },
            stock: {
                stockRuns += 1; return 2
            })
        #expect(value == 2 && stockRuns == 1 && !forced.enabled)
    }
}
