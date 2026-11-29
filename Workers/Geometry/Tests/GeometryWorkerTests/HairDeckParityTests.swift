// SPDX-License-Identifier: MIT
import CoreGraphics
import Foundation
import IntegrationKit
import MLX
import MLXNN
import Testing
@testable import GeometryWorker
@testable import MLXHairDeck

/// Parity with hyz317/HairDeck @ cb20f70, captured once by `Workers/Geometry/scripts/hairdeck_capture.py` on MPS under
/// the maker's bf16 autocast, on the maker's demo picture ex01.png. Heavy: HAIRDECK_PARITY is the captured
/// safetensors, HAIRDECK_WEIGHTS the hyz317/HairDeck snapshot (FP32, cast to FP16 here as Get does), HAIRDECK_DINO a
/// directory with DINOv3 ViT-L/16's model.safetensors. Each component gets the reference's own input; tolerances are
/// BF16's.
@Suite(.serialized)
struct HairDeckParityTests {
    static let env = ProcessInfo.processInfo.environment
    static var enabled: Bool { env["HAIRDECK_PARITY"] != nil && env["HAIRDECK_WEIGHTS"] != nil && env["HAIRDECK_DINO"] != nil }

    static func load(_ module: Module, _ file: URL, _ map: @escaping (String, MLXArray) -> (String, MLXArray)?) throws {
        try NativeParameters.initializeRandom(module)
        _ = try NativePrecisionTier("fp16").load(
            module, archives: [file], map: { key, value in map(key, value).map { ($0.0, $0.1.asType(.float16)) } }, eligible: { _, _ in false })
        try NativeParameters.requireHalf(Dictionary(uniqueKeysWithValues: module.parameters().flattened()))
        module.train(false)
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
        let ref = try MLX.loadArrays(url: URL(fileURLWithPath: Self.env["HAIRDECK_PARITY"]!))
        let shapes: [String: [Int]] = [
            "crop": [448, 448, 3], "matte": [448, 448], "box": [4], "image": [1167, 1000, 4], "dino": [1, 789, 1024], "dit.x": [1, 192, 40],
            "dit.v": [2, 192, 40], "x0": [1, 192, 40], "tokens": [1, 192, 40], "vae.z": [107, 32], "vae.n": [107], "vae.feat": [107, 128, 5],
            "color.x": [1, 192, 40], "color.lab": [1, 192, 16, 3], "chain.cond": [1, 192, 40], "chain.x": [1, 48, 27], "chain.v": [2, 48, 27]
        ]
        for (key, shape) in shapes { #expect(ref[key]?.shape == shape, "\(key): \(ref[key]?.shape ?? [])") }
        let w = URL(fileURLWithPath: Self.env["HAIRDECK_WEIGHTS"]!)

        // Model input: the RGBA picture, its alpha as the matte, the reference's box.
        let image = ref["image"]!.asType(.uint8)
        let h = image.dim(0), wd = image.dim(1)
        let rgb = image[0..., 0..., ..<3].reshaped([-1]).asArray(UInt8.self), alpha = image[0..., 0..., 3].reshaped([-1]).asArray(UInt8.self)
        let b = ref["box"]!.asArray(Float.self).map(Double.init)
        let crop = HairDeckCrop.modelInput(rgb: rgb, matte: alpha, width: wd, height: h, box: (b[0], b[1], b[2], b[3]), size: 448)
        let refCrop = ref["crop"]!.reshaped([-1]).asArray(Float.self)
        let cropDiff = zip(crop, refCrop).map { abs(Float($0) - $1) }
        print("PARITY crop: max |byte diff| \(cropDiff.max()!), mean \(cropDiff.reduce(0, +) / Float(cropDiff.count))")
        #expect(cropDiff.max()! <= 2)
        let matte = HairDeckCrop.matteInput(matte: alpha, width: wd, height: h, box: (b[0], b[1], b[2], b[3]), size: 448)
        let refMatte = ref["matte"]!.reshaped([-1]).asArray(Float.self)
        let matteAgree = Float(zip(matte, refMatte).filter { $0 == ($1 > 0.5) }.count) / Float(matte.count)
        print("PARITY matte: agreement \(matteAgree)")
        #expect(matteAgree > 0.999)

        // DINOv3 ViT-L/16 on the reference crop.
        let dino = HairDeckDINOv3(.released)
        try Self.load(dino, URL(fileURLWithPath: Self.env["HAIRDECK_DINO"]!).appendingPathComponent("model.safetensors"), HairDeckDINOv3.load)
        let tokens = try dino(HairDeckDINOv3.normalize(ref["crop"]!))
        Self.expectClose("DINOv3 tokens", tokens, ref["dino"]!)

        // Image DiT: one step (conditional and null rows) on the reference tokens.
        let image0 = HairDeckSetDiT(.image, condition: .image)
        try Self.load(image0, w.appendingPathComponent(HairDeckWeights.imageModel), HairDeckWeights.loader(HairDeckWeights.image))
        let ctx = image0.encodeCondition(ref["dino"]!)
        let x = ref["dit.x"]!
        let v = image0(concatenated([x, x]), t: MLXArray([Float(0.7), 0.7]), ctx: concatenated([ctx, ctx]), drop: [false, true])
        Self.expectClose("image DiT velocity (t 0.7, cond + null)", v, ref["dit.v"]!)
        // The full 50-step sample from the reference's noise (chained in FP16: looser).
        let sample = try image0.sample(ref["x0"]!, ctx: ctx, steps: 50, cfg: 2)
        Self.expectClose("image DiT 50-step sample (chained)", sample, ref["tokens"]!, relative: 0.1, cosine: 0.99)
        let refRows = HairDeckEngine.rows(ref["tokens"]!), ourRows = HairDeckEngine.rows(sample)
        let tok = try HairDeckTokenizer(
            tokenStats: Data(contentsOf: w.appendingPathComponent(HairDeckWeights.tokenStats)),
            latentStats: Data(contentsOf: w.appendingPathComponent(HairDeckWeights.latentStats)))
        let agree = zip(refRows, ourRows).filter { tok.exists($0) == tok.exists($1) }.count
        print("PARITY 50-step sample: existing cards \(ourRows.filter(tok.exists).count) vs \(refRows.filter(tok.exists).count), slot agreement \(agree)/192")

        // Card VAE decoder on the reference latents.
        let vae = HairDeckCardDecoder(.released)
        try Self.load(vae, w.appendingPathComponent(HairDeckWeights.cardVAE), HairDeckWeights.loader(HairDeckWeights.vae))
        let z = ref["vae.z"]!
        let counts = vae.counts(z).asArray(Int32.self).map(Int.init)
        let refCounts = ref["vae.n"]!.asArray(Float.self).map { Int($0) }
        let countAgree = zip(counts, refCounts).filter { $0 == $1 }.count
        print("PARITY card VAE point counts: \(countAgree)/\(counts.count) equal")
        #expect(Double(countAgree) >= 0.95 * Double(counts.count))
        let norm = try HairDeckCards.Norm(json: Data(contentsOf: w.appendingPathComponent(HairDeckWeights.vaeStats)))
        let feat = vae.decode(z, counts: refCounts) * MLXArray(norm.sd.map(Float.init)) + MLXArray(norm.mu.map(Float.init))
        let mask = (MLXArray(0..<128).reshaped([1, 128]) .< MLXArray(refCounts.map(Int32.init)).reshaped([-1, 1])).asType(.float32)
        Self.expectClose("card VAE decoded features", feat * expandedDimensions(mask, axis: -1), ref["vae.feat"]!)
        let cards = HairDeckEngine(
            dino: dino, image: image0, color: nil, chain: nil, vae: vae, tokenizer: tok, norm: norm, chainMu: [], chainSd: []
        ).decodeCards(refRows)
        #expect(cards.count == 107)

        // Colour model on the reference's clean, signed tokens.
        let color = HairDeckColorDiT(.image)
        try Self.load(color, w.appendingPathComponent(HairDeckWeights.colorModel), HairDeckWeights.loader(HairDeckWeights.color))
        let signed = tok.signNormals(tok.clean(refRows))
        Self.expectClose("clean + signed tokens", HairDeckEngine.array(signed), ref["color.x"]!, relative: 1e-5, cosine: 0.99999)
        let cctx = color.encodeContext(tokens: ref["dino"]!, crop: ref["crop"]!, matte: ref["matte"]!)
        Self.expectClose("colour model Lab", color(ref["color.x"]!, ctx: cctx), ref["color.lab"]!)

        // Chain DiT: one step on the reference's card tokens.
        let chain = HairDeckSetDiT(.chain, condition: .chain)
        try Self.load(chain, w.appendingPathComponent(HairDeckWeights.chainModel), HairDeckWeights.loader(HairDeckWeights.chain))
        Self.expectClose("clean tokens (chain condition)", HairDeckEngine.array(tok.clean(refRows)), ref["chain.cond"]!, relative: 1e-5, cosine: 0.99999)
        let chainCtx = chain.encodeCondition(ref["chain.cond"]!)
        let cx = ref["chain.x"]!
        let cv = chain(concatenated([cx, cx]), t: MLXArray([Float(0.6), 0.6]), ctx: concatenated([chainCtx, chainCtx]), drop: [false, true])
        Self.expectClose("chain DiT velocity (t 0.6, cond + null)", cv, ref["chain.v"]!)
        // The whole chain sample (Euler 50, CFG 2) from the reference's seed-0 noise: values and the chain count.
        let chains = try chain.sample(ref["chain.x0"]!, ctx: chainCtx, steps: 50, cfg: 2)
        Self.expectClose("chain DiT 50-step sample (chained)", chains, ref["chain.sample"]!, relative: 0.1, cosine: 0.99)
        let ours = HairDeckEngine.rows(chains).filter { $0[26] > 0 }.count, theirs = HairDeckEngine.rows(ref["chain.sample"]!).filter { $0[26] > 0 }.count
        print("PARITY chain sample: \(ours) chains vs \(theirs)")
        #expect(abs(ours - theirs) <= 2)
    }
}
