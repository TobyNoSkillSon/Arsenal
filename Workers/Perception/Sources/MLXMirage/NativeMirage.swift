// SPDX-License-Identifier: MIT
import Foundation
import MLX
import IntegrationKit
import PerceptionSupport
import ArsenalWire

/// Arsenal adapter for Cactus Compute's Mirage: one image -> the maker's JSON record (`cactus_describe`).
public final class NativeMirage: NativeModel {
    public let architecture = "mirage"
    public let operations: Set<String> = ["describe_image"]
    private(set) var weights: MirageWeights?
    private var tokenizer: MirageTokenizer?
    public init() {}
    public var parameters: [String: MLXArray] { weights?.raw ?? [:] }
    /// Weights, the derived matrices built at Load, and the measured activation peak of one request.
    public var peakBytes: Int {
        guard let weights else { return 0 }
        return weights.raw.values.reduce(0) { $0 + $1.nbytes } + weights.cachedBytes + Self.activationAllowance
    }
    /// Largest MLX peak above the resident weights and derived matrices in one `describe_image` request, measured by the
    /// heavy smoke (`MirageParity.describeSmoke`) over its test images: 127.5 MB on 8 Nov 2026 (cats, street, invoice;
    /// 163 MB resident), declared with 50% headroom.
    public static let activationAllowance = 192 << 20

    public func load(_ context: NativeLoadContext, cancellation: NativeCancellation) throws {
        guard !context.randomWeights else { throw PerceptionIO.error("Mirage has no random-weight graph; load the converted checkpoint.") }
        guard context.precision == "fp16" else { throw PerceptionIO.error("Mirage runs at FP16 only.") }
        try cancellation.check()
        let loaded: MirageWeights
        do { loaded = try MirageWeights(directory: context.weights) } catch let error as MirageError { throw PerceptionIO.error(error.description) }
        tokenizer = try MirageTokenizer(blob: loaded.tokenizer)
        loaded.prepare()
        weights = loaded
    }

    public func unload() { weights = nil; tokenizer = nil }

    public func run(_ operation: String, input: JSONObject, cancellation: NativeCancellation, emit: (WireFrame) throws -> Void) throws -> JSONObject {
        guard operation == "describe_image", let weights, let tokenizer else { throw PerceptionIO.error("Unsupported operation or unloaded model.") }
        let request: MirageRequest
        do { request = try MirageRequest(input) } catch let error as MirageError { throw PerceptionIO.error(error.description) }
        let image: (bytes: [UInt8], width: Int, height: Int)
        do { image = try MirageRGB.read(PerceptionIO.path(input, "image")) } catch let error as MirageError { throw PerceptionIO.error(error.description) }
        let record: MiragePipeline.Result
        do {
            record = try MiragePipeline(weights: weights, tokenizer: tokenizer).describe(
                rgb: image.bytes, width: image.width, height: image.height, request: request, check: { try cancellation.check() })
        } catch let error as MirageError { throw PerceptionIO.error(error.description) }
        guard let object = try? JSONDecoder().decode(JSONObject.self, from: Data(record.json)) else {
            throw WorkerFailure(code: NativeOutputParsingFailure.code, message: "Mirage produced a record that is not valid JSON.")
        }
        return object
    }
}

/// The request: the engine's options JSON (validated by `MirageOptions`), language and keywords.
public struct MirageRequest {
    public var options: MirageOptions
    public var language: Int
    public var keywords: String
    public init(options: MirageOptions = MirageOptions(), language: Int = 0, keywords: String = "") {
        self.options = options; self.language = language; self.keywords = keywords
    }
    static let optionKeys = [
        "sections", "fields", "mask_format", "conf", "text_conf", "max_objects", "max_text_lines", "iou", "nms", "agnostic_nms",
        "keyword_bias", "mask_threshold", "mask_tolerance", "max_tokens"
    ]
    public init(_ input: JSONObject) throws {
        var options: JSONObject = [:]
        for key in Self.optionKeys { if let value = input[key] { options[key] = value } }
        self.options = try MirageOptions(json: try JSONEncoder().encode(options))
        language = try MirageVocab.languageIndex(input["language"]?.string)
        keywords = (input["keywords"]?.array ?? []).compactMap(\.string).joined(separator: "\n")
    }
}

/// The whole `cactus_describe` path: letterbox, encoder, heads, reader, slots, memory, decoder, JSON.
public struct MiragePipeline {
    let weights: MirageWeights
    let tokenizer: MirageTokenizer
    public init(weights: MirageWeights, tokenizer: MirageTokenizer) { self.weights = weights; self.tokenizer = tokenizer }

    public struct Result {
        public let json: [UInt8]
        public let text: [UInt8]
        public let ids: [Int]
        public let objects: [MirageBox], lines: [MirageBox], strings: [String]
    }

    /// Reader windows per GPU graph: one line's windows run in groups of this many, so a long line never builds one
    /// unbounded graph (each window is 48 x 320 pixels; activations about 5 MB per window in float32).
    public static let readerChunk = 8

    /// Consecutive window ranges of at most `readerChunk`.
    public static func chunks(_ count: Int) -> [Range<Int>] {
        stride(from: 0, to: count, by: readerChunk).map { $0..<Swift.min($0 + readerChunk, count) }
    }

    public func describe(rgb: [UInt8], width: Int, height: Int, request: MirageRequest, check: () throws -> Void = {}) throws -> Result {
        try MirageRGB.checkShape(width: width, height: height)
        guard rgb.count == width * height * 3 else { throw MirageError("RGB data length must be width * height * 3.") }
        let options = request.options
        let (canvas, cw, ch) = MirageImage.canvas(rgb: rgb, width: width, height: height)
        let encoded = try MirageEncoder(weights)(canvas: canvas, newWidth: cw, newHeight: ch, check: check)
        let heads = MirageHeadsNet(weights)
        let dense = heads.dense(top: encoded.tokens, stage2: encoded.stage2, stage3: encoded.stage3, newWidth: cw, newHeight: ch)
        let (objects, lines) = MirageGrid.ground(dense: dense.out, contentHeight: ch, contentWidth: cw, options: options)
        try check()
        // OCR reader on the original image, one string per text line.
        var strings: [String] = []
        for box in lines {
            let crop = MirageGrid.regionCrop(rgb: rgb, width: width, height: height, box: box, contentWidth: cw, contentHeight: ch)
            let windows = MirageGrid.readerWindows(crop: crop.crop, width: crop.width)
            var ids: [Int] = []
            for chunk in Self.chunks(windows.count) {
                let part = Array(windows[chunk])
                let logits = heads.readLogits(windows: part.flatMap(\.buffer), count: part.count)
                for (window, values) in zip(part, logits) {
                    let got = MirageGrid.windowIds(logits: values, offset: window.offset, width: crop.width)
                    ids += got.ids
                }
                try check()
            }
            strings.append(MirageGrid.ctc(ids: ids, table: weights.characters))
        }
        try check()
        // Masks: prototypes x per-box coefficients, kept only on the box's own cells.
        var maskTable: [[Float]] = []
        if !objects.isEmpty && options.field("mask") {
            let protos = heads.prototypes(stage1: encoded.stage1, feat: dense.feat, newWidth: cw, newHeight: ch)
            let insideRows = (ch + 7) / 8, insideCols = (cw + 7) / 8
            let patches: [[Int]] = objects.map { box in
                let (_, cx, cy) = MirageGrid.boxCells(box, grid: 64)
                var cells: [Int] = []
                for a in 0..<5 {
                    for b in 0..<5 {
                        let r = cy - 2 + a, c = cx - 2 + b
                        cells.append(r >= 0 && r < 64 && c >= 0 && c < 64 && r < insideRows && c < insideCols ? r * 64 + c : -1)
                    }
                }
                return cells
            }
            let probabilities = heads.masks(prototypes: protos, coefficients: heads.coefficients(feat: dense.feat, cells: patches))
            maskTable = zip(objects, probabilities).map { box, p in
                var m = [Float](repeating: 0, count: 128 * 128)
                for i in MirageGrid.maskCells(box) { m[i] = p[i] }
                return m
            }
        }
        // Memory: kept grid cells (+ gated 2D sinusoid), then one slot row per detection and per text line.
        let boxes = objects + lines
        let content = encoded.mask.map { UInt8($0 ? 1 : 0) }
        var pooling = [Float](repeating: 0, count: boxes.count * 256)
        for (k, box) in boxes.enumerated() {
            let cells = MirageGrid.poolCells(box, contentMask: content)
            for c in cells { pooling[k * 256 + c] = 1 / Float(cells.count) }
        }
        let slots = heads.slots(
            top: encoded.tokens, feat: dense.feat, pooling: pooling,
            centres: boxes.map {
                let c = MirageGrid.slotCell($0); return c.cy * 64 + c.cx
            },
            fourier: boxes.flatMap { MirageGrid.fourier($0) },
            ids: (0..<boxes.count).map { $0 < objects.count ? MirageVocab.detectionBase + $0 : MirageVocab.regionBase + ($0 - objects.count) })
        let kept = encoded.mask.enumerated().compactMap { $0.element ? Int32($0.offset) : nil }
        let gate = 1 / (1 + Foundation.exp(-weights.scalar("pe_gate")))
        let cells = (take(encoded.tokens, MLXArray(kept), axis: 0).asType(.float32) + take(Self.sinusoid, MLXArray(kept), axis: 0) * gate).asType(.float16)
        let memory = concatenated([cells, slots], axis: 0)
        eval(memory); try check()
        let decoder = MirageDecoder(weights, memory: memory)
        let trie = request.keywords.isEmpty ? nil : MirageKeywordTrie(tokenizer: tokenizer, keywords: request.keywords)
        let generated = try mirageGenerate(
            options: options, language: request.language, detections: objects.count, regions: lines.count, tokenizer: tokenizer, trie: trie
        ) { token in
            try check(); return decoder.step(token)
        }
        let grounding = MirageGrounding(
            objects: objects, lines: lines, strings: strings, sx: Float(512) / Float(cw), sy: Float(512) / Float(ch), maskRes: 128,
            width: width, height: height, mask: maskTable.isEmpty ? nil : { maskTable[$0] })
        let json = mirageJSON(text: generated.text, options: options, grounding: grounding)
        return Result(json: json, text: generated.text, ids: generated.ids, objects: objects, lines: lines, strings: strings)
    }

    /// The engine's constant 2D sinusoid table (+0x13a0) [256, 512] float32: cell (y, x) ->
    /// [sin(y f), cos(y f), sin(x f), cos(x f)], 128 each, f_i = exp(-ln(10000) i / 127).
    static let sinusoid: MLXArray = {
        var table = [Float](repeating: 0, count: 256 * 512)
        for cell in 0..<256 {
            let y = Double(cell / 16), x = Double(cell % 16)
            for i in 0..<128 {
                let f = Foundation.exp(-Foundation.log(10000.0) * Double(i) / 127)
                table[cell * 512 + i] = Float(Foundation.sin(y * f)); table[cell * 512 + 128 + i] = Float(Foundation.cos(y * f))
                table[cell * 512 + 256 + i] = Float(Foundation.sin(x * f)); table[cell * 512 + 384 + i] = Float(Foundation.cos(x * f))
            }
        }
        return MLXArray(table, [256, 512])
    }()
}
