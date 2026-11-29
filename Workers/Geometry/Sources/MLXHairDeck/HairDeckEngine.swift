// SPDX-License-Identifier: Apache-2.0
// HairDeck's image pipeline after preprocessing (hairdeck/infer/image.py Pipeline.sample / card_colors / chains) and
// the model-input crop (hairdeck/data/crop.py, data/illus.py).
import Foundation
import MLX
import MLXRandom
import MLXTrellis

public enum HairDeckCrop {
    /// `box_of` / `crop_box` at inference: the union of the hair and face boxes `(x0, y0, x1, y1)` (exclusive), made
    /// square around its centre with an 8 % margin on each side.
    public static func box(hair: (Double, Double, Double, Double)?, face: (Double, Double, Double, Double)?, margin: Double = 0.08) -> (Double, Double, Double, Double)? {
        let b: (Double, Double, Double, Double)
        switch (hair, face) {
        case (nil, nil): return nil
        case let (h?, nil): b = h
        case let (nil, f?): b = f
        case let (h?, f?): b = (min(h.0, f.0), min(h.1, f.1), max(h.2, f.2), max(h.3, f.3))
        }
        let cx = (b.0 + b.2) / 2, cy = (b.1 + b.3) / 2, side = max(b.2 - b.0, b.3 - b.1) * (1 + 2 * margin)
        return (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    }

    /// Box of a row-major mask, exclusive, or nil when empty.
    public static func maskBox(_ m: [Bool], width: Int, height: Int) -> (Double, Double, Double, Double)? {
        var x0 = width, y0 = height, x1 = -1, y1 = -1
        for y in 0..<height {
            for x in 0..<width where m[y * width + x] {
                x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y)
            }
        }
        return x1 < 0 ? nil : (Double(x0), Double(y0), Double(x1 + 1), Double(y1 + 1))
    }

    static func pixelBox(_ box: (Double, Double, Double, Double)) -> (Int, Int, Int, Int) {
        func r(_ v: Double) -> Int { Int(v.rounded(.toNearestOrEven)) }
        return (r(box.0), r(box.1), r(box.2), r(box.3))
    }

    /// The model input: the image matted onto white with the person matte (`composite`), cut to `box` with white outside
    /// the image and resized to `size` with Pillow's bicubic filter on premultiplied RGBA (`crop_white`). RGB bytes.
    public static func modelInput(rgb: [UInt8], matte: [UInt8], width: Int, height: Int, box: (Double, Double, Double, Double), size: Int) -> [UInt8] {
        let (x0, y0, x1, y1) = pixelBox(box)
        let cw = max(1, x1 - x0), ch = max(1, y1 - y0)
        var canvas = [UInt8](repeating: 0, count: cw * ch * 4) // premultiplied; opaque inside the image
        for y in 0..<ch {
            let sy = y + y0
            guard sy >= 0, sy < height else { continue }
            for x in 0..<cw {
                let sx = x + x0
                guard sx >= 0, sx < width else { continue }
                let s = sy * width + sx, a = Int(matte[s]), o = (y * cw + x) * 4
                for k in 0..<3 { // alpha_composite onto white
                    canvas[o + k] = UInt8((Int(rgb[3 * s + k]) * a + 255 * (255 - a) + 127) / 255)
                }
                canvas[o + 3] = 255
            }
        }
        let r = TrellisResample.resize(canvas, width: cw, height: ch, channels: 4, targetWidth: size, targetHeight: size, filter: .bicubic)
        var out = [UInt8](repeating: 255, count: size * size * 3)
        for i in 0..<(size * size) {
            let a = Int(r[4 * i + 3])
            for k in 0..<3 { out[3 * i + k] = UInt8(min(255, Int(r[4 * i + k]) + 255 - a)) }
        }
        return out
    }

    /// The person matte cut to the model input with Pillow's nearest filter, thresholded at 127 (all true when empty).
    public static func matteInput(matte: [UInt8], width: Int, height: Int, box: (Double, Double, Double, Double), size: Int) -> [Bool] {
        let (x0, y0, x1, y1) = pixelBox(box)
        let cw = max(1, x1 - x0), ch = max(1, y1 - y0)
        var out = [Bool](repeating: false, count: size * size)
        for y in 0..<size {
            let sy = min(ch - 1, Int((Double(y) + 0.5) * Double(ch) / Double(size))) + y0
            for x in 0..<size {
                let sx = min(cw - 1, Int((Double(x) + 0.5) * Double(cw) / Double(size))) + x0
                out[y * size + x] = sx >= 0 && sx < width && sy >= 0 && sy < height && matte[sy * width + sx] > 127
            }
        }
        return out.contains(true) ? out : [Bool](repeating: true, count: size * size)
    }
}

/// The loaded networks and statistics of one HairDeck release.
public final class HairDeckEngine {
    public struct Variation {
        public var seed: UInt64
        public var cards: [HairDeckCard]
        public var cardColors: [[[Double]]]?
        public var chains: [HairDeckCards.Chain]?
        public var tokens: [[Double]]
    }

    public let dino: HairDeckDINOv3
    public let image: HairDeckSetDiT
    public let color: HairDeckColorDiT?
    public let chain: HairDeckSetDiT?
    public let vae: HairDeckCardDecoder
    public let tokenizer: HairDeckTokenizer
    public let norm: HairDeckCards.Norm
    public let chainMu: [Double], chainSd: [Double]
    public let resolution: Int
    public let slots: Int
    public let chainSlots = 48

    public init(
        dino: HairDeckDINOv3, image: HairDeckSetDiT, color: HairDeckColorDiT?, chain: HairDeckSetDiT?, vae: HairDeckCardDecoder,
        tokenizer: HairDeckTokenizer, norm: HairDeckCards.Norm, chainMu: [Double], chainSd: [Double], resolution: Int = 448, slots: Int = 192
    ) {
        self.dino = dino; self.image = image; self.color = color; self.chain = chain; self.vae = vae
        self.tokenizer = tokenizer; self.norm = norm; self.chainMu = chainMu; self.chainSd = chainSd
        self.resolution = resolution; self.slots = slots
    }

    static func rows(_ x: MLXArray) -> [[Double]] {
        let n = x.dim(-2), d = x.dim(-1), v = f32(x).reshaped([n, d]).asArray(Float.self)
        return (0..<n).map { i in (0..<d).map { Double(v[i * d + $0]) } }
    }

    static func array(_ rows: [[Double]]) -> MLXArray {
        MLXArray(rows.flatMap { $0.map(Float.init) }, [1, rows.count, rows.first?.count ?? 0])
    }

    /// DINOv3 tokens of the model input `(S, S, 3)` bytes.
    public func encode(crop: [UInt8], checkpoint: () throws -> Void = {}) throws -> MLXArray {
        let s = resolution
        let pixels = HairDeckDINOv3.normalize(MLXArray(crop.map(Float.init), [s, s, 3]))
        let tokens = try dino(pixels, checkpoint: checkpoint)
        eval(tokens)
        return tokens
    }

    /// Card VAE decoding of the existing tokens -> cards (tokens_to_cards).
    public func decodeCards(_ rows: [[Double]]) -> [HairDeckCard] {
        let ex = rows.filter { tokenizer.exists($0) }
        guard !ex.isEmpty else { return [] }
        let z = MLXArray(ex.flatMap { tokenizer.latent($0).map(Float.init) }, [ex.count, tokenizer.zdim])
        let counts = vae.counts(z).asArray(Int32.self).map(Int.init)
        let feat = vae.decode(z, counts: counts)
        eval(feat)
        let l = vae.config.length, all = feat.asArray(Float.self)
        let features = (0..<ex.count).map { Array(all[($0 * l * 5)..<(($0 + 1) * l * 5)]) }
        return HairDeckCards.assemble(tokens: rows, tokenizer: tokenizer, features: features, counts: counts, norm: norm)
    }

    /// The whole generation for one model input: per seed the image DiT sample (Euler, CFG), the cards, their colours and
    /// the chains.
    public func generate(
        crop: [UInt8], matte: [Bool], seeds: [UInt64], steps: Int, cfg: Float, colors: Bool, chains: Bool,
        progress: (String, Double) -> Void = { _, _ in }, checkpoint: () throws -> Void = {}
    ) throws -> [Variation] {
        progress("Reading the image", 0.02)
        let tokens = try encode(crop: crop, checkpoint: checkpoint)
        let ctx = image.encodeCondition(tokens)
        eval(ctx)
        var colorCtx: MLXArray?
        if colors, let color {
            let s = resolution
            colorCtx = color.encodeContext(tokens: tokens, crop: MLXArray(crop.map(Float.init), [s, s, 3]), matte: MLXArray(matte.map { $0 ? Float(1) : 0 }, [s, s]))
            eval(colorCtx!)
        }
        var out: [Variation] = []
        for (k, seed) in seeds.enumerated() {
            let share = 1 / Double(seeds.count), base = 0.05 + 0.9 * Double(k) * share
            let x0 = MLXRandom.normal([1, slots, tokenizer.dim], key: MLXRandom.key(seed))
            var step = 0
            let x = try image.sample(x0, ctx: ctx, steps: steps, cfg: cfg) {
                try checkpoint()
                progress("Generating cards (seed \(seed))", base + 0.6 * share * Double(step) / Double(steps)); step += 1
            }
            let rows = Self.rows(x)
            try HairDeckError.requireFinite(rows.joined(), "card tokens (seed \(seed))")
            progress("Decoding cards (seed \(seed))", base + 0.65 * share)
            let cards = decodeCards(rows)
            try HairDeckError.requireFinite(cards.lazy.flatMap { $0.points.joined() }, "card geometry (seed \(seed))")
            var cardColors: [[[Double]]]?
            let clean = tokenizer.clean(rows)
            if let colorCtx, let color, !cards.isEmpty {
                let signed = tokenizer.signNormals(clean)
                let lab = color(Self.array(signed), ctx: colorCtx)
                eval(lab)
                let v = lab.asArray(Float.self), per = HairDeckColorDiT.bins * 3
                try HairDeckError.requireFinite(v.lazy.map(Double.init), "card colours (seed \(seed))")
                cardColors = signed.indices.filter { tokenizer.exists(signed[$0]) }.map { slot in
                    (0..<HairDeckColorDiT.bins).map { b in
                        let o = slot * per + b * 3
                        return HairDeckCards.labToSRGB([Double(v[o]), Double(v[o + 1]), Double(v[o + 2])]).map { ($0 * 1e4).rounded() / 1e4 }
                    }
                }
            }
            var chainList: [HairDeckCards.Chain]?
            if chains, let chain, !cards.isEmpty {
                progress("Placing spring bones (seed \(seed))", base + 0.75 * share)
                let cctx = chain.encodeCondition(Self.array(clean))
                let n0 = MLXRandom.normal([1, chainSlots, chain.config.tokenDim], key: MLXRandom.key(seed &+ 0x5EED))
                // upstream samples chains with its own fixed schedule: Euler 50, CFG 2
                let xc = try chain.sample(n0, ctx: cctx, steps: 50, cfg: 2, checkpoint: checkpoint)
                let chainRows = Self.rows(xc)
                try HairDeckError.requireFinite(chainRows.joined(), "spring-bone chains (seed \(seed))")
                chainList = HairDeckCards.decodeChains(chainRows, mu: chainMu, sd: chainSd)
            }
            out.append(Variation(seed: seed, cards: cards, cardColors: cardColors, chains: chainList, tokens: rows))
        }
        return out
    }
}
