// SPDX-License-Identifier: MIT
import Foundation
import IntegrationKit
import MLX
import MLXNN
import Testing
@testable import GeometryWorker
@testable import MLXSolv3R

/// Parity with ubc-vision/solv3r @ ef8da34, captured once by `Workers/Geometry/scripts/solv3r_capture.py` on MPS in BF16
/// (weights BF16, MPS BF16 autocast as upstream's CUDA autocast) on four views of the maker's `desk` example at
/// 378 x 504. Heavy: SOLV3R_PARITY_DIR holds `reference.safetensors`, SOLV3R_WEIGHTS the jgkwak/solv3r snapshot
/// (FP32, cast to FP16 here as Get does). Each component gets the reference's own input; tolerances are BF16's.
@Suite(.serialized)
struct Solv3RParityTests {
    static let env = ProcessInfo.processInfo.environment
    static var enabled: Bool { env["SOLV3R_PARITY_DIR"] != nil && env["SOLV3R_WEIGHTS"] != nil }

    static func network() throws -> Solv3RNetwork {
        let network = Solv3RNetwork(.released)
        try NativeParameters.initializeRandom(network)
        let file = URL(fileURLWithPath: env["SOLV3R_WEIGHTS"]!).appendingPathComponent("solv3r.safetensors")
        _ = try NativePrecisionTier("fp16").load(
            network, archives: [file], map: { key, value in Solv3RWeights.load(key, value).map { ($0.0, $0.1.asType(.float16)) } }, eligible: Solv3RWeights.eligible)
        try NativeParameters.requireHalf(Dictionary(uniqueKeysWithValues: network.parameters().flattened()))
        network.train(false)
        return network
    }

    @discardableResult
    static func expectClose(_ name: String, _ candidate: MLXArray, _ reference: MLXArray, relative: Float = 1.0 / 32, cosine minimum: Float = 0.999) -> (Float, Float) {
        #expect(candidate.shape == reference.shape, "\(name) shape \(candidate.shape) != \(reference.shape)")
        let a = candidate.asType(.float32).reshaped([-1]), b = reference.asType(.float32).reshaped([-1])
        let cosine = ((a * b).sum() / (sqrt((a * a).sum()) * sqrt((b * b).sum()) + 1e-20)).item(Float.self)
        let rel = (sqrt(((a - b) * (a - b)).sum()) / (sqrt((b * b).sum()) + 1e-20)).item(Float.self)
        let maxAbs = abs(a - b).max().item(Float.self)
        print("PARITY \(name): relL2 \(rel) cosine \(cosine) maxAbs \(maxAbs)")
        #expect(cosine > minimum, "\(name) cosine \(cosine)")
        #expect(rel < relative, "\(name) relL2 \(rel)")
        return (rel, cosine)
    }

    @Test(.heavy, .enabled(if: enabled))
    func componentsMatchTheMakersCode() throws {
        NativeRuntime.prepare()
        let ref = try MLX.loadArrays(url: URL(fileURLWithPath: Self.env["SOLV3R_PARITY_DIR"]!).appendingPathComponent("reference.safetensors"))
        for key in [
            "images", "pos_embed", "enc_tokens", "x0", "pos", "z1", "z8", "z16", "residuals", "depth", "depth_conf", "rays", "world_points", "pose_enc", "c2w", "K", "ray_tokens",
            "depth_tokens"
        ] {
            #expect(ref[key] != nil, "reference lacks \(key)")
        }
        let network = try Self.network()
        let images = ref["images"]!.transposed(0, 2, 3, 1) // (S, 3, H, W) -> (S, H, W, 3)
        let s = images.dim(0), h = images.dim(1), w = images.dim(2)
        #expect(s == 4 && h == 378 && w == 504)

        // Encoder: position embeddings (float32), then the patch tokens from the reference images.
        Self.expectClose("pos_embed (bicubic antialias)", network.encoder.interpolatedPosEmbed(h0: h / 14, w0: w / 14), ref["pos_embed"]!, relative: 1.0 / 256, cosine: 0.99999)
        let tokens = try network.encodeImages(images)
        Self.expectClose("encoder tokens", tokens, ref["enc_tokens"]!)

        // Solver: the context from the reference tokens; one call from x0; N calls chained in FP16.
        let ctx = network.context(tokens: ref["enc_tokens"]!.asType(.float16), height: h, width: w)
        Self.expectClose("x0", ctx.x0, ref["x0"]!, relative: 1e-2, cosine: 0.9999)
        #expect(ctx.pos.asArray(Int32.self) == ref["pos"]!.asType(.int32).asArray(Int32.self))
        Self.expectClose("one solver call (x0 -> z1)", network.step(ctx.x0, ctx), ref["z1"]!)
        let solve = try network.solve(ctx, stop: .fixed(calls: 16))
        let chain8 = try network.solve(ctx, stop: .fixed(calls: 8)).state
        Self.expectClose("state after 8 calls", chain8, ref["z8"]!, relative: 0.05, cosine: 0.998)
        Self.expectClose("state after 16 calls", solve.state, ref["z16"]!, relative: 0.05, cosine: 0.998)
        let refChanges = ref["residuals"]!.asArray(Float.self)
        print("PARITY changes MLX \(solve.changes.prefix(16).map { String(format: "%.4f", $0) }) ref \(refChanges.prefix(16).map { String(format: "%.4f", $0) })")
        for (a, b) in zip(solve.changes, refChanges) { #expect(abs(Float(a) - b) < 0.1 * b + 2e-3) }
        let adaptive = try network.solve(ctx, stop: .paperAdaptive)
        let refStop = Int(ref["adaptive_stop"]!.asArray(Int64.self)[0])
        print("PARITY adaptive stop MLX \(adaptive.calls) ref \(refStop)")
        #expect(abs(adaptive.calls - refStop) <= 2)

        // Heads on the reference's 16-call state.
        let z16 = ref["z16"]!.asType(.float16)
        let headTokens = network.headTokens(z16, ctx)
        Self.expectClose("ray head transformer", headTokens.ray, ref["ray_tokens"]!)
        Self.expectClose("depth head transformer", headTokens.depth, ref["depth_tokens"]!)
        let out = try network.decode(z16, ctx)
        Self.expectClose("rays", out.rays, ref["rays"]!)
        Self.expectClose("depth", out.depth, ref["depth"]![.ellipsis, 0])
        Self.expectClose("depth confidence", out.confidence, ref["depth_conf"]!)
        Self.expectClose("world points", out.points, ref["world_points"]!)
        Self.expectClose("pose encoding", out.poseEncoding, ref["pose_enc"]!)
        let pose = out.poseEncoding.asArray(Float.self)
        var c2w: [Float] = [], k: [Float] = []
        for v in 0..<s {
            let camera = Solv3RCamera(poseEncoding: pose[(9 * v)..<(9 * v + 9)].map(Double.init), height: h, width: w)
            c2w += camera.c2w.flatMap { $0.map(Float.init) }; k += camera.k.flatMap { $0.map(Float.init) }
        }
        Self.expectClose("c2w", MLXArray(c2w, [s, 4, 4]), ref["c2w"]!)
        Self.expectClose("K", MLXArray(k, [s, 3, 3]), ref["K"]!)

        // End to end in FP16 from the reference images.
        let ownContext = network.context(tokens: tokens, height: h, width: w)
        let e2e = try network.decode(try network.solve(ownContext, stop: .fixed(calls: 16)).state, ownContext)
        Self.expectClose("end to end depth (16 calls)", e2e.depth, ref["depth"]![.ellipsis, 0], relative: 0.1, cosine: 0.99)
        Self.expectClose("end to end pose encoding (16 calls)", e2e.poseEncoding, ref["pose_enc"]!, relative: 0.1, cosine: 0.99)
    }
}
