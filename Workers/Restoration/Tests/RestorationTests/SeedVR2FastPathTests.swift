// SPDX-License-Identifier: MIT
// SeedVR2's optimized paths on a small random-weight graph: batched window attention with shared RoPE tables and the
// channels-last VAE must reproduce stock bit for bit, and a forced failure (ARSENAL_FASTPATH_FAIL) must leave stock.
import Foundation
@testable import RestorationWorker
import Testing
import IntegrationKit
import MLX
import MLXNN
import MLXRandom
import ModelPrecision
@testable import SeedVR2Native

@Suite(.serialized)
struct SeedVR2FastPathTests {
    private func graph() throws -> (SeedVR2Transformer, SeedVR2VAE) {
        var config = SeedVR2Config.r3B
        config.vidDim = 128; config.heads = 1; config.txtInDim = 64
        config.numLayers = 2; config.mmLayers = 1; config.expandRatio = 2
        let transformer = SeedVR2Transformer(config), vae = SeedVR2VAE(blockOut: [64, 64, 64, 64])
        try NativeParameters.initializeRandom(transformer); try NativeParameters.initializeRandom(vae)
        return (transformer, vae)
    }

    @Test(.heavy) func batchedWindowsMatchStockExactly() throws {
        NativeRuntime.prepare()
        let (transformer, _) = try graph()
        // 48 x 80 latent: 24 x 40 tokens in four window sizes (plain layer) and more in the shifted layer.
        let x = MLXRandom.normal([1, 33, 1, 48, 80], key: MLXRandom.key(3)).asType(.float16)
        let text = MLXRandom.normal([1, 7, 64], key: MLXRandom.key(4)).asType(.float16)
        let t = MLXArray(Float(1000)).asType(.float16)
        let stock = transformer(x, text, timestep: t), fast = transformer(x, text, timestep: t, fast: SeedVR2FastPath())
        let d = FastPathDifference.of(fast: fast, stock: stock)
        #expect(d.relativeRMS == 0 && d.relativeMax == 0 && d.finite, "\(d)")
    }

    @Test(.heavy) func channelsLastVAEMatchesStockExactly() throws {
        NativeRuntime.prepare()
        let (_, vae) = try graph()
        let image = MLXRandom.uniform(low: -1, high: 1, [1, 3, 5, 64, 96], key: MLXRandom.key(5)).asType(.float16)
        let latent = MLXRandom.normal([1, 16, 2, 8, 12], key: MLXRandom.key(6)).asType(.float16)
        for (fast, stock) in [(vae.encodeFast(image), vae.encode(image)), (vae.decodeFast(latent), vae.decode(latent))] {
            let d = FastPathDifference.of(fast: fast, stock: stock)
            #expect(d.relativeRMS == 0 && d.relativeMax == 0 && d.finite, "\(d)")
        }
        // Tiled: the same blending around either body.
        let wide = MLXRandom.normal([1, 16, 1, 8, 40], key: MLXRandom.key(7)).asType(.float16)
        let d = FastPathDifference.of(fast: vae.decodeFast(wide, tile: 128), stock: vae.decode(wide, tile: 128))
        #expect(d.relativeRMS == 0 && d.relativeMax == 0, "\(d)")
    }

    @Test(.heavy) func forcedFailureServesStock() throws {
        let failing = FastPathSwitch(site: "seedvr2.vae", environment: ["ARSENAL_FASTPATH_FAIL": "seedvr2.vae"])
        let gate = FastPathGate(family: "restoration-test", storage: nil, host: .init(gpuName: "test-\(UUID())", gpuArchitecture: "x", osBuild: "x"))
        let key = gate.key(model: "seedvr2-3b", precision: "fp16", revision: "test", weights: nil)
        let verdict = gate.verdict(key: key, model: "seedvr2-3b", tolerance: .fp16) {
            [(try failing.checkArm { MLXArray(Float(1)) }, MLXArray(Float(1)))]
        }
        #expect(!verdict.isFast)
        failing.set(.fast("test"))
        #expect(try failing.run(fast: { 1 }, stock: { 2 }) == 2)
        #expect(!failing.enabled)
    }
}
