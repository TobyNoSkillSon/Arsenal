// SPDX-License-Identifier: MIT
import CoreGraphics
import Foundation
import ImageIO
import IntegrationKit
import MLX
import MLXHairDeck
import MLXNN
import MLXTrellis
import SAM31
import ArsenalWire
import UniformTypeIdentifiers

/// HairDeck: one character image -> stylised hair cards with per-card colours and spring-bone chains, as GLB.
/// Preprocessing: the person matte is the input's alpha (the host's BiRefNet pre-step cuts the character out); SAM 3.1
/// text grounding finds the hair and the face, whose box (8 % margin, square) is the 448 px model input.
public final class HairDeckAdapter: NativeModel {
    public let architecture = "hairdeck"
    public let operations: Set<String> = ["image_to_hair"]
    public var peakBytes: Int { Memory.peakMemory }
    private var engine: HairDeckEngine?
    private var sam: SAM31Model?
    private var modules: [String: Module] = [:]
    private var lab = false
    public var parameters: [String: MLXArray] {
        var all: [String: MLXArray] = [:]
        for (component, module) in modules { for (name, value) in module.parameters().flattened() { all[component + "." + name] = value } }
        return all
    }
    public init() {}

    public static let recipe = "cast:geometry-hairdeck-v1"
    /// `[[asset]] into` components: DINOv3 is cast like the release; SAM 3.1 goes through the sam3.1 folder's own
    /// conversion of Meta's checkpoint.
    public static let components = ["hairdeck-dinov3": HairDeckWeights.dinoComponent, "hairdeck-sam31": HairDeckWeights.samComponent]
    public static var conversion: NativeConversion {
        NativeConversion(recipe: recipe) { context, cancellation in
            try context.convertTree(from: context.source, cancellation: cancellation, eligible: HairDeckWeights.eligible)
            let fm = FileManager.default
            let dino = context.destination.appendingPathComponent(HairDeckWeights.dinoComponent)
            if !fm.fileExists(atPath: dino.path) {
                guard let asset = context.assets["hairdeck-dinov3"] else { throw WorkerFailure(code: "missing_asset", message: "Missing component asset hairdeck-dinov3") }
                try context.convertTree(from: asset, into: HairDeckWeights.dinoComponent, cancellation: cancellation, eligible: HairDeckWeights.eligible)
            }
            let samDir = context.destination.appendingPathComponent(HairDeckWeights.samComponent)
            if !fm.fileExists(atPath: samDir.path) {
                guard let asset = context.assets["hairdeck-sam31"] else { throw WorkerFailure(code: "missing_asset", message: "Missing component asset hairdeck-sam31") }
                try NativeSAM31.convertComponent(source: asset, destination: samDir, half: context.half, cancellation: cancellation)
            }
            return try context.receipt(cancellation: cancellation)
        }
    }

    public func load(_ context: NativeLoadContext, cancellation: NativeCancellation) throws {
        try cancellation.check()
        guard context.precision == "fp16" else { throw failure("HairDeck ships its FP16 format only.") }
        lab = context.randomWeights
        let w = context.weights
        let dino = HairDeckDINOv3(lab ? .lab : .released)
        let image = HairDeckSetDiT(lab ? .labImage : .image, condition: .image)
        let color = HairDeckColorDiT(lab ? .labImage : .image)
        let chain = HairDeckSetDiT(lab ? .labChain : .chain, condition: .chain)
        let vae = HairDeckCardDecoder(lab ? .lab : .released)
        modules = ["dino": dino, "image": image, "color": color, "chain": chain, "vae": vae]
        let tokenizer: HairDeckTokenizer, norm: HairDeckCards.Norm, chainMu: [Double], chainSd: [Double]
        if lab {
            for (index, module) in modules.values.enumerated() { try NativeParameters.initializeRandom(module, seed: UInt64(31 + index)) }
            tokenizer = HairDeckTokenizer(rootMu: [0, 0.47, 0], rootSd: [0.05, 0.05, 0.05], latentMu: Array(repeating: 0, count: 32), latentSd: Array(repeating: 1, count: 32))
            norm = HairDeckCards.Norm(mu: [0, 0, 0, 0.008, 0.004], sd: [0.07, 0.07, 0.07, 0.01, 0.005])
            chainMu = Array(repeating: 0, count: 26); chainSd = Array(repeating: 0.05, count: 26)
        } else {
            let tier = try NativePrecisionTier("fp16")
            func load(_ module: Module, _ file: String, _ name: @escaping (String) -> String?) throws {
                try cancellation.check()
                _ = try tier.load(module, archives: [w.appendingPathComponent(file)], map: HairDeckWeights.loader(name), eligible: HairDeckWeights.eligible)
            }
            _ = try tier.load(
                dino, archives: [w.appendingPathComponent(HairDeckWeights.dinoComponent + "/model.safetensors")], map: HairDeckDINOv3.load, eligible: HairDeckWeights.eligible)
            try load(image, HairDeckWeights.imageModel, HairDeckWeights.image)
            try load(color, HairDeckWeights.colorModel, HairDeckWeights.color)
            try load(chain, HairDeckWeights.chainModel, HairDeckWeights.chain)
            try load(vae, HairDeckWeights.cardVAE, HairDeckWeights.vae)
            tokenizer = try HairDeckTokenizer(
                tokenStats: Data(contentsOf: w.appendingPathComponent(HairDeckWeights.tokenStats)),
                latentStats: Data(contentsOf: w.appendingPathComponent(HairDeckWeights.latentStats)))
            norm = try HairDeckCards.Norm(json: Data(contentsOf: w.appendingPathComponent(HairDeckWeights.vaeStats)))
            let stats = try JSONSerialization.jsonObject(with: Data(contentsOf: w.appendingPathComponent(HairDeckWeights.chainStats))) as? [String: Any]
            guard let mu = stats?["mu"] as? [NSNumber], let sd = stats?["sd"] as? [NSNumber], mu.count == 26, sd.count == 26 else {
                throw failure("HairDeck's chain statistics are malformed.")
            }
            chainMu = mu.map(\.doubleValue); chainSd = sd.map(\.doubleValue)
            try cancellation.check()
            sam = try SAM31Model.component(weights: w.appendingPathComponent(HairDeckWeights.samComponent), tokenizer: Self.asset(context, "clip-bpe"))
        }
        for module in modules.values { module.train(false) }
        try NativeParameters.requireHalf(parameters)
        engine = HairDeckEngine(
            dino: dino, image: image, color: color, chain: chain, vae: vae, tokenizer: tokenizer, norm: norm, chainMu: chainMu, chainSd: chainSd,
            resolution: lab ? 32 : 448, slots: lab ? 8 : 192)
        try cancellation.check()
    }

    static func asset(_ context: NativeLoadContext, _ id: String) throws -> URL {
        guard let url = context.assets[id] else { throw WorkerFailure(code: "missing_asset", message: "HairDeck needs its \(id) asset.") }
        return url
    }

    struct Request: Equatable {
        var path: String, seed: UInt64, variations: Int, steps: Int, cfg: Float, chains: Bool, colors: Bool
    }

    static func request(_ input: JSONObject) throws -> Request {
        func number(_ key: String, _ fallback: Double, _ range: ClosedRange<Double>, integer: Bool = false) throws -> Double {
            guard let value = input[key] else { return fallback }
            guard let n = value.number, n.isFinite, range.contains(n), !integer || n.rounded(.towardZero) == n else {
                throw WorkerFailure(
                    code: "invalid_request", message: "HairDeck \(key) must be \(integer ? "an integer" : "a number") in \(range.lowerBound)...\(range.upperBound).")
            }
            return n
        }
        guard let path = input["image"]?.object?["path"]?.string else { throw WorkerFailure(code: "invalid_request", message: "image_to_hair needs an image.") }
        func flag(_ key: String) throws -> Bool {
            guard let v = input[key] else { return true }
            guard let b = v.bool else { throw WorkerFailure(code: "invalid_request", message: "HairDeck \(key) must be true or false.") }
            return b
        }
        return Request(
            path: path, seed: UInt64(try number("seed", 0, 0...4_294_967_295, integer: true)), variations: Int(try number("variations", 1, 1...4, integer: true)),
            steps: Int(try number("steps", 50, 1...100, integer: true)), cfg: Float(try number("cfg", 2, 1...6)), chains: try flag("chains"), colors: try flag("colors"))
    }

    public func run(_ operation: String, input: JSONObject, cancellation: NativeCancellation, emit: (WireFrame) throws -> Void) throws -> JSONObject {
        do {
            return try makeHair(operation, input: input, cancellation: cancellation, emit: emit)
        } catch let error as HairDeckError {
            throw Self.workerFailure(error)
        }
    }

    /// HairDeck's own errors (non-finite generated values, an invalid mesh, malformed statistics) as the worker reply.
    static func workerFailure(_ error: HairDeckError) -> WorkerFailure { WorkerFailure(code: error.code, message: error.description) }

    private func makeHair(_ operation: String, input: JSONObject, cancellation: NativeCancellation, emit: (WireFrame) throws -> Void) throws -> JSONObject {
        guard operation == "image_to_hair", let engine else { throw WorkerFailure(code: "not_loaded", message: "Load HairDeck before making hair.") }
        guard let output = input["out_dir"]?.string else { throw failure("image_to_hair requires an output directory.") }
        let request = try Self.request(input)
        let root = URL(fileURLWithPath: output)
        func progress(_ label: String, _ fraction: Double) {
            try? emit(.json(["event": "progress", "message": .string(label), "label": .string(label), "step": .number((fraction * 100).rounded()), "total": 100]))
        }
        try cancellation.check()
        progress("Finding the hair", 0.01)
        let picture = try HairDeckPicture(URL(fileURLWithPath: request.path))
        var notes: [String] = picture.notes
        let masks: HairDeckPrep.Masks
        if let sam {
            masks = try HairDeckPrep.masks(picture, sam: sam, cancellation: cancellation)
        } else {
            masks = HairDeckPrep.Masks(hair: [Bool](repeating: true, count: picture.width * picture.height), face: [], fallback: false)
        }
        if masks.fallback { notes.append("box_from_low_scores") }
        let hairBox = HairDeckCrop.maskBox(masks.hair, width: picture.width, height: picture.height)
        let faceBox = masks.face.isEmpty ? nil : HairDeckCrop.maskBox(masks.face, width: picture.width, height: picture.height)
        guard let box = HairDeckCrop.box(hair: hairBox, face: faceBox) else {
            throw WorkerFailure(code: "no_head", message: "HairDeck could not find the character's hair or face in this image. Try an image in which the head is clearly visible.")
        }
        if hairBox == nil { notes.append("no_hair") }
        let size = engine.resolution
        let crop = HairDeckCrop.modelInput(rgb: picture.rgb, matte: picture.matte, width: picture.width, height: picture.height, box: box, size: size)
        let matte = HairDeckCrop.matteInput(matte: picture.matte, width: picture.width, height: picture.height, box: box, size: size)
        let seeds = (0..<request.variations).map { request.seed + UInt64($0) }
        let variations = try engine.generate(
            crop: crop, matte: matte, seeds: seeds, steps: request.steps, cfg: request.cfg, colors: request.colors, chains: request.chains,
            progress: { progress($0, $1) }, checkpoint: { try cancellation.check() })
        try cancellation.check()
        progress("Writing GLB", 0.97)
        var files: [JSONValue] = []
        let inputFile = root.appendingPathComponent("model_input.png")
        try HairDeckPicture.writePNG(crop, width: size, height: size, to: inputFile)
        files.append(.object(try NativeMedia.file(inputFile, root: root, mime: "image/png", id: "model_input")))
        let hairColor = HairDeckCards.hairColor(rgb: picture.rgb, hair: masks.hair)
        let written = try Self.writeVariations(variations, root: root, hairColor: hairColor, notes: &notes)
        files += written.files
        let records = written.records
        progress("Done", 1)
        return [
            "files": .array(files), "variations": .array(records),
            "box": .array([box.0, box.1, box.2, box.3].map { .number(($0 * 10).rounded() / 10) }),
            "frame": "head frame: metres, y up, face toward +z", "notes": .array(notes.map { .string($0) })
        ]
    }

    public func unload() { engine = nil; sam = nil; modules.removeAll(); Memory.clearCache() }

    /// Writes each variation's cards JSON, hair GLB (cards and head proxy), chains GLB and chains JSON. A card can have
    /// three points and still draw nothing (every face degenerate), so success means at least one hair GLB was written,
    /// not that some card had points: a request whose every hair mesh is empty fails with `no_hair_cards`.
    static func writeVariations(_ variations: [HairDeckEngine.Variation], root: URL, hairColor: [Double], notes: inout [String]) throws -> (
        files: [JSONValue], records: [JSONValue]
    ) {
        let head = HairDeckScene.headMesh()
        var files: [JSONValue] = [], records: [JSONValue] = []
        var wroteHair = false
        for v in variations {
            let s = v.seed
            var record: JSONObject = ["seed": .number(Double(s)), "cards": .number(Double(v.cards.count)), "colors": .bool(v.cardColors != nil)]
            let cardsFile = root.appendingPathComponent("cards_seed\(s).json")
            try cardsJSON(v.cards, colors: v.cardColors).write(to: cardsFile)
            files.append(.object(try NativeMedia.file(cardsFile, root: root, mime: "application/json", id: "cards-\(s)")))
            if let hair = HairDeckScene.hairMesh(v.cards, hairColor: hairColor, cardColors: v.cardColors) {
                let glb = root.appendingPathComponent("hair_seed\(s).glb")
                try HairDeckScene.glb([hair, head]).write(to: glb)
                files.append(.object(try NativeMedia.file(glb, root: root, mime: "model/gltf-binary", id: "hair-\(s)")))
                wroteHair = true
                if let chains = v.chains, let tubes = HairDeckScene.chainMesh(chains) {
                    let rigged = root.appendingPathComponent("hair_seed\(s)_chains.glb")
                    try HairDeckScene.glb([hair, head, tubes]).write(to: rigged)
                    files.append(.object(try NativeMedia.file(rigged, root: root, mime: "model/gltf-binary", id: "hair-chains-\(s)")))
                }
            } else {
                notes.append("no_cards_seed\(s)")
            }
            if let chains = v.chains {
                record["chains"] = .number(Double(chains.count))
                let chainsFile = root.appendingPathComponent("chains_seed\(s).json")
                try chainsJSON(chains).write(to: chainsFile)
                files.append(.object(try NativeMedia.file(chainsFile, root: root, mime: "application/json", id: "chains-\(s)")))
            }
            records.append(.object(record))
        }
        guard wroteHair else {
            throw WorkerFailure(code: "no_hair_cards", message: "HairDeck generated no hair cards for this image. Try another seed or image.")
        }
        return (files, records)
    }

    private func failure(_ text: String) -> WorkerFailure { WorkerFailure(code: "invalid_request", message: text) }

    /// `cards_to_json`: `[{shape, seq (n x 8), colors (16 x 3 sRGB)}]`.
    static func cardsJSON(_ cards: [HairDeckCard], colors: [[[Double]]]?) throws -> Data {
        let rows: [[String: Any]] = cards.enumerated().map { j, c in
            var d: [String: Any] = ["shape": c.shape == 1 ? "triangle" : "square", "seq": c.points]
            if let colors { d["colors"] = colors[j] }
            return d
        }
        return try json(rows, "cards")
    }

    static func chainsJSON(_ chains: [HairDeckCards.Chain]) throws -> Data {
        try json(chains.map { ["path": $0.path, "joints": $0.joints, "n_joints": $0.joints.count, "stiffness": $0.stiffness] as [String: Any] }, "chains")
    }

    /// Foundation's writer raises an Objective-C exception (the worker dies) on NaN or infinity; refuse them first.
    static func json(_ object: Any, _ what: String) throws -> Data {
        guard JSONSerialization.isValidJSONObject(object) else {
            throw HairDeckError("HairDeck produced non-finite \(what); no files were written for it.", code: "non_finite_output")
        }
        return try JSONSerialization.data(withJSONObject: object)
    }
}

/// The input image as HairDeck reads it: upright (EXIF), at most 4096 px on the long side, RGB bytes, and the person
/// matte: the input's alpha when at least 0.1 % of it is below 250, else opaque. `samInput` is the image the masks are
/// found on (a transparent input composited onto black, as upstream).
struct HairDeckPicture {
    let width: Int, height: Int
    let rgb: [UInt8], matte: [UInt8]
    let hasAlpha: Bool
    var notes: [String] = []

    init(_ url: URL) throws {
        let raw = try NativeMedia.image(url)
        var image = raw
        if let source = CGImageSourceCreateWithURL(url as CFURL, nil),
            let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
            let orientation = properties[kCGImagePropertyOrientation] as? Int, orientation != 1,
            let upright = CGImageSourceCreateThumbnailAtIndex(
                source, 0,
                [
                    kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                    kCGImageSourceThumbnailMaxPixelSize: max(raw.width, raw.height), kCGImageSourceShouldCacheImmediately: true
                ] as CFDictionary)
        {
            image = upright
            notes.append("EXIF orientation applied")
        }
        var w = image.width, h = image.height
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let space = CGColorSpace(name: CGColorSpace.sRGB)!
        guard
            let ctx = CGContext(
                data: &rgba, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: space,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { throw WorkerFailure(code: "invalid_request", message: "Cannot decode the image.") }
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        // un-premultiply (the stored colours under partial alpha)
        for i in 0..<(w * h) {
            let a = Int(rgba[4 * i + 3])
            if a > 0 && a < 255 { for k in 0..<3 { rgba[4 * i + k] = UInt8(min(255, (Int(rgba[4 * i + k]) * 255 + a / 2) / a)) } }
        }
        if max(w, h) > 4096 {
            let s = 4096 / Double(max(w, h)), nw = Int((Double(w) * s).rounded()), nh = Int((Double(h) * s).rounded())
            notes.append("downscaled from \(w)x\(h)")
            rgba = TrellisResample.resize(rgba, width: w, height: h, channels: 4, targetWidth: nw, targetHeight: nh, filter: .lanczos)
            w = nw; h = nh
        }
        width = w; height = h
        var rgb = [UInt8](repeating: 0, count: w * h * 3), alpha = [UInt8](repeating: 255, count: w * h)
        var below = 0
        for i in 0..<(w * h) {
            rgb[3 * i] = rgba[4 * i]; rgb[3 * i + 1] = rgba[4 * i + 1]; rgb[3 * i + 2] = rgba[4 * i + 2]
            alpha[i] = rgba[4 * i + 3]
            if alpha[i] < 250 { below += 1 }
        }
        hasAlpha = image.alphaInfo != .none && image.alphaInfo != .noneSkipLast && image.alphaInfo != .noneSkipFirst && Double(below) > 0.001 * Double(w * h)
        self.rgb = rgb
        matte = hasAlpha ? alpha : [UInt8](repeating: 255, count: w * h)
        if hasAlpha { notes.append("input_alpha") }
    }

    /// The image SAM 3.1 sees: transparent inputs composited onto black.
    func samInput() throws -> CGImage {
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for i in 0..<(width * height) {
            let a = hasAlpha ? Int(matte[i]) : 255
            for k in 0..<3 { bytes[4 * i + k] = UInt8((Int(rgb[3 * i + k]) * a + 127) / 255) }
        }
        return try Self.cgImage(bytes, width: width, height: height, channels: 4)
    }

    static func cgImage(_ bytes: [UInt8], width: Int, height: Int, channels: Int) throws -> CGImage {
        let info: CGImageAlphaInfo = channels == 4 ? .noneSkipLast : .none
        guard let provider = CGDataProvider(data: Data(bytes) as CFData),
            let image = CGImage(
                width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8 * channels, bytesPerRow: width * channels,
                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: info.rawValue), provider: provider,
                decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { throw WorkerFailure(code: "invalid_request", message: "Cannot build an image.") }
        return image
    }

    static func writePNG(_ rgb: [UInt8], width: Int, height: Int, to url: URL) throws {
        let image = try cgImage(rgb, width: width, height: height, channels: 3)
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw WorkerFailure(code: "io", message: "Cannot write PNG.")
        }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { throw WorkerFailure(code: "io", message: "Cannot write PNG.") }
    }
}

/// The hair and face masks of HairDeck's released preprocessing preset "best" (hairdeck/prep/recipe.py), from SAM 3.1
/// text grounding at full resolution.
enum HairDeckPrep {
    struct Masks { var hair: [Bool]; var face: [Bool]; var fallback: Bool }
    /// One SAM instance: its score, its mask at the working resolution and that mask's area; `id` indexes its full mask.
    struct Instance { let score: Float; let id: Int; var work: [Bool] = []; var area = 0 }

    static let prompts = ["person": 0.4, "anime character": 0.4, "hair": 0.5, "face": 0.5, "fur": 0.5]
    static let lowest: Float = 0.2 // box_fallback

    /// Selection on masks at the working resolution (long side 1024), as upstream; the chosen instances are then drawn at
    /// full resolution.
    static func select(_ inst: [String: [Instance]]) -> (hair: [Instance], face: Instance?, fallback: Bool) {
        func cands(_ prompts: [String], _ t: Float) -> [Instance] { prompts.flatMap { (inst[$0] ?? []).filter { $0.score > t } } }
        func overlap(_ a: Instance, _ b: [Bool]) -> Int { zip(a.work, b).reduce(0) { $0 + ($1.0 && $1.1 ? 1 : 0) } }
        var fallback = false
        var fc = cands(["face"], 0.5)
        if fc.isEmpty && cands(["hair"], 0.5).isEmpty {
            fc = Array(cands(["face"], lowest).sorted { $0.score > $1.score }.prefix(1))
            fallback = true
        }
        var face: Instance?
        if !fc.isEmpty {
            let pc = cands(["person", "anime character"], 0.4)
            if let top = pc.max(by: { $0.area < $1.area }) {
                let inside = fc.filter { Double(overlap($0, top.work)) > 0.5 * Double(max(1, $0.area)) }
                face = (inside.isEmpty ? fc : inside).max { $0.score < $1.score }
            } else {
                face = fc.max { $0.score < $1.score }
            }
        }
        var hc = cands(["hair"], 0.5)
        if hc.isEmpty && fallback { hc = Array(cands(["hair"], lowest).sorted { $0.score > $1.score }.prefix(1)) }
        if hc.count > 1 {
            let mc = cands(["fur"], 0.5)
            if !mc.isEmpty, let top = hc.max(by: { $0.score < $1.score }) {
                var fur = [Bool](repeating: false, count: mc[0].work.count)
                for m in mc { for i in fur.indices where m.work[i] { fur[i] = true } }
                hc = hc.filter { $0.id == top.id || Double(overlap($0, fur)) < 0.5 * Double(max(1, $0.area)) }
            }
        }
        return (hc, face, fallback)
    }

    static func masks(_ picture: HairDeckPicture, sam: SAM31Model, cancellation: NativeCancellation) throws -> Masks {
        let frame = try sam.encode(try picture.samInput())
        let s = min(1, 1024 / Double(max(picture.width, picture.height)))
        let work = CGSize(width: max(1, (Double(picture.width) * s).rounded()), height: max(1, (Double(picture.height) * s).rounded()))
        var inst: [String: [Instance]] = [:], found: [Mask] = []
        for prompt in prompts.keys.sorted() {
            try cancellation.check()
            inst[prompt] = try sam.detect(frame, text: prompt, scoreThreshold: lowest).filter { $0.score > lowest }.map { d in
                let up = d.mask.upsampled(to: work).bytes.map { $0 > 127 }
                found.append(d.mask)
                return Instance(score: d.score, id: found.count - 1, work: up, area: up.reduce(0) { $0 + ($1 ? 1 : 0) })
            }
        }
        let chosen = select(inst)
        let full = CGSize(width: picture.width, height: picture.height)
        func draw(_ list: [Instance]) -> [Bool] {
            var out = [Bool](repeating: false, count: picture.width * picture.height)
            for i in list { for (k, b) in found[i.id].upsampled(to: full).bytes.enumerated() where b > 127 { out[k] = true } }
            if picture.hasAlpha { for k in out.indices where picture.matte[k] <= 127 { out[k] = false } }
            return out
        }
        return Masks(hair: draw(chosen.hair), face: chosen.face.map { draw([$0]) } ?? [], fallback: chosen.fallback)
    }
}
