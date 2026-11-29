// SPDX-License-Identifier: MIT
import Foundation
import MLX
import Testing
import IntegrationKit
import ArsenalWire
@testable import MLXMirage

/// Opt-in model check (`scripts/test.sh --heavy --filter MirageParity`), lab paths from the environment:
/// - MIRAGE_SOURCE: a folder with the pinned `mirage.safetensors`, `mirage.cact`, `config.json` as regular files;
/// - MIRAGE_SNAPSHOT: where the Get conversion (`cast:mirage-v1`) is written (reused when present);
/// - MIRAGE_PARITY: per-component fixtures captured once from the NumPy reference of the maker's engine on the same
///   weights rounded to FP16 (`<image>.safetensors` + `<image>.json`); MIRAGE_PARITY_OUT: the report written here.
/// Every component is fed the reference's own saved inputs; numbers are relative L2 and cosine.
/// Each test is reported as skipped, never as a pass, when its inputs are not set.
@Suite(.serialized) struct MirageParity {
    static func has(_ names: String...) -> Bool { names.allSatisfy { ProcessInfo.processInfo.environment[$0] != nil } }
    init() { if let path = ProcessInfo.processInfo.environment["ARSENAL_TEST_METALLIB"] { setTestMetallib(URL(fileURLWithPath: path)) } }
    struct Metric: Codable { var component: String; var relL2: Double; var cosine: Double }

    static func compare(_ name: String, _ got: MLXArray, _ want: MLXArray) -> Metric {
        let a = got.asType(.float32).reshaped([-1]), b = want.asType(.float32).reshaped([-1])
        let diff = sqrt(sum((a - b) * (a - b))).item(Float.self), norm = sqrt(sum(b * b)).item(Float.self)
        let cos = (sum(a * b) / (sqrt(sum(a * a)) * sqrt(sum(b * b)) + 1e-30)).item(Float.self)
        return Metric(component: name, relL2: Double(norm > 0 ? diff / norm : diff), cosine: Double(cos))
    }

    /// asArray on an empty [0, 5] tensor traps; an empty box list is simply [].
    static func floats(_ array: MLXArray) -> [Float] { array.size == 0 ? [] : array.asType(.float32).asArray(Float.self) }

    static func snapshot() throws -> URL? {
        let env = ProcessInfo.processInfo.environment
        guard let source = env["MIRAGE_SOURCE"], let target = env["MIRAGE_SNAPSHOT"] else { return nil }
        let dst = URL(fileURLWithPath: target)
        if !FileManager.default.fileExists(atPath: dst.appendingPathComponent(MirageWeights.tables).path) {
            _ = try MirageConversion.conversion.run(
                ["src_dir": .string(source), "dst_dir": .string(target), "dtype": "fp16", "group_size": 64, "recipe": .string(MirageConversion.recipe)],
                cancellation: NativeCancellation())
        }
        return dst
    }

    @Test(.heavy, .enabled(if: MirageParity.has("MIRAGE_SOURCE", "MIRAGE_SNAPSHOT", "MIRAGE_PARITY"), "set MIRAGE_SOURCE, MIRAGE_SNAPSHOT and MIRAGE_PARITY"))
    func componentsMatchTheEngineReference() throws {
        let env = ProcessInfo.processInfo.environment
        let snapshot = try #require(try Self.snapshot()), fixtures = try #require(env["MIRAGE_PARITY"])
        let w = try MirageWeights(directory: snapshot)
        #expect(w.raw.count == 542)
        #expect(w.raw.values.allSatisfy { $0.dtype == .float16 })
        let tokenizer = try MirageTokenizer(blob: w.tokenizer)
        var report: [String: [Metric]] = [:]
        var agreement: [String: [String: Int]] = [:]
        let names = try FileManager.default.contentsOfDirectory(atPath: fixtures).filter { $0.hasSuffix(".safetensors") }.sorted()
        #expect(!names.isEmpty)
        for file in names {
            let image = String(file.dropLast(".safetensors".count))
            let f = try loadArrays(url: URL(fileURLWithPath: fixtures).appendingPathComponent(file))
            let info =
                try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: fixtures).appendingPathComponent(image + ".json")))
                as? [String: Any] ?? [:]
            let cw = info["newW"] as? Int ?? 0, ch = info["newH"] as? Int ?? 0
            var m: [Metric] = []
            func want(_ key: String) throws -> MLXArray { try #require(f[key], "fixture \(image) lacks \(key)") }
            // Encoder: stem from the saved canvas; each block from the reference's own block input.
            let encoder = MirageEncoder(w)
            let canvas = try want("canvas").asArray(UInt8.self)
            let enc = try encoder(canvas: canvas, newWidth: cw, newHeight: ch)
            m.append(Self.compare("stem stage 1", enc.stage1, try want("stage1")))
            m.append(Self.compare("stem stage 2", enc.stage2, try want("stage2")))
            m.append(Self.compare("stem stage 3", enc.stage3, try want("stage3")))
            let rows = max(ch >> 5, 1), cols = max(cw >> 5, 1)
            let tokenMask = MirageOps.gridMask(16, validRows: rows, validCols: cols).reshaped([256, 1])
            for b in 0..<16 {
                let input = b == 0 ? try want("stem_tok") : try want("body\(b - 1)")
                m.append(Self.compare("body block \(b)", encoder.body(input.asType(.float32), b, tokenMask), try want("body\(b)")))
            }
            let mask260 = concatenated([tokenMask, MLXArray.ones([4, 1], dtype: .float16)], axis: 0)
            let keyBias = MLX.where(mask260.reshaped([1, 1, 1, 260]) .> 0, MLXArray(Float16(0)), MLXArray(Float16(-30000)))
            for i in 0..<12 {
                let input = i == 0 ? try want("top_in") : try want("top\(i - 1)")
                let (cos, sin) = MirageEncoder.rope
                m.append(Self.compare("attention block \(i)", encoder.top(input.asType(.float32), i, mask260, keyBias, cos, sin), try want("top\(i)")))
            }
            m.append(Self.compare("encoder tokens (free-running)", enc.tokens, try want("tokens")))
            // Heads from the reference's encoder outputs.
            let heads = MirageHeadsNet(w)
            let tokens = try want("tokens").asType(.float16)
            let dense = heads.dense(
                top: tokens, stage2: try want("stage2").asType(.float16), stage3: try want("stage3").asType(.float16), newWidth: cw, newHeight: ch)
            let refOut = try want("dense_out")
            let inside = refOut.reshaped([-1, 10])[0..., 0] .> -9999
            m.append(
                Self.compare(
                    "dense head output (content cells)", MLXArray(dense.out, [4096, 10]) * inside.reshaped([-1, 1]), refOut.reshaped([4096, 10]) * inside.reshaped([-1, 1])))
            m.append(Self.compare("dense features", dense.feat, try want("feat")))
            let feat = try want("feat").asType(.float16).reshaped([64, 64, 128])
            let protos = heads.prototypes(stage1: try want("stage1").asType(.float16), feat: feat, newWidth: cw, newHeight: ch)
            m.append(Self.compare("mask prototypes", protos, try want("protos")))
            let objects = Self.floats(try want("objects"))
            let boxes = stride(from: 0, to: objects.count, by: 5).map {
                MirageBox(x0: objects[$0], y0: objects[$0 + 1], x1: objects[$0 + 2], y1: objects[$0 + 3], score: objects[$0 + 4])
            }
            let ownBoxes = MirageGrid.ground(dense: dense.out, contentHeight: ch, contentWidth: cw, options: MirageOptions()).objects
            agreement[image, default: [:]]["boxes identical (of reference)"] = zip(ownBoxes, boxes).filter { $0 == $1 }.count
            agreement[image, default: [:]]["reference boxes"] = boxes.count
            if !boxes.isEmpty {
                let insideRows = (ch + 7) / 8, insideCols = (cw + 7) / 8
                let patches: [[Int]] = boxes.map { box in
                    let (_, cx, cy) = MirageGrid.boxCells(box, grid: 64)
                    return (0..<25).map { k in
                        let r = cy - 2 + k / 5, c = cx - 2 + k % 5
                        return r >= 0 && r < 64 && c >= 0 && c < 64 && r < insideRows && c < insideCols ? r * 64 + c : -1
                    }
                }
                let coef = heads.coefficients(feat: feat, cells: patches)
                m.append(Self.compare("mask coefficients", coef, try want("coef")))
                let probabilities = heads.masks(prototypes: try want("protos"), coefficients: try want("coef"))
                let selected: [Float] = zip(boxes, probabilities).flatMap { box, p -> [Float] in
                    var out = [Float](repeating: 0, count: 16384)
                    for i in MirageGrid.maskCells(box) { out[i] = p[i] }
                    return out
                }
                m.append(Self.compare("object masks", MLXArray(selected), try want("masks")))
            }
            if let windows = f["reader_windows"], let logits = f["reader_logits"] {
                let n = windows.dim(0)
                let got = heads.readLogits(windows: windows.asArray(UInt8.self), count: n)
                m.append(Self.compare("OCR reader logits", MLXArray(got.flatMap { $0 }), logits))
            }
            let regions = Self.floats(try want("regions"))
            let lines = stride(from: 0, to: regions.count, by: 5).map {
                MirageBox(x0: regions[$0], y0: regions[$0 + 1], x1: regions[$0 + 2], y1: regions[$0 + 3], score: regions[$0 + 4])
            }
            let all = boxes + lines
            if !all.isEmpty {
                var mask = [UInt8](repeating: 0, count: 256)
                for r in 0..<rows { for c in 0..<cols { mask[r * 16 + c] = 1 } }
                var pooling = [Float](repeating: 0, count: all.count * 256)
                for (k, box) in all.enumerated() {
                    let cells = MirageGrid.poolCells(box, contentMask: mask)
                    for c in cells { pooling[k * 256 + c] = 1 / Float(cells.count) }
                }
                let slots = heads.slots(
                    top: tokens, feat: feat, pooling: pooling,
                    centres: all.map {
                        let c = MirageGrid.slotCell($0); return c.cy * 64 + c.cx
                    },
                    fourier: all.flatMap { MirageGrid.fourier($0) },
                    ids: (0..<all.count).map { $0 < boxes.count ? MirageVocab.detectionBase + $0 : MirageVocab.regionBase + ($0 - boxes.count) })
                m.append(Self.compare("slot memory rows", slots, try want("slot_rows")))
            }
            // Decoder: teacher-forced on the reference memory and token sequence.
            let decoder = MirageDecoder(w, memory: try want("memory").asType(.float16))
            let ids = try want("ids").asArray(Int32.self).map(Int.init)
            let refLogits = try want("logits")
            let prompt = [MirageVocab.bos, MirageVocab.text]
            var stepLogits: [[Float]] = []
            var agree = 0
            let feed = prompt + ids
            for (k, token) in feed.enumerated() {
                let logits = decoder.step(token)
                if k < refLogits.dim(0) { stepLogits.append(logits) }
                if k >= 1, k < feed.count - 1 {
                    agree += mirageConstrainedArgmax(logits, detections: boxes.count, regions: lines.count) == feed[k + 1] ? 1 : 0
                }
            }
            m.append(Self.compare("decoder logits, first \(stepLogits.count) steps (teacher-forced)", MLXArray(stepLogits.flatMap { $0 }), refLogits))
            agreement[image, default: [:]]["decoder next-token agreement (teacher-forced)"] = agree
            agreement[image, default: [:]]["decoder steps"] = max(feed.count - 2, 0)
            _ = tokenizer
            report[image] = m
            for metric in m {
                #expect(metric.cosine >= 0.99, "\(image) \(metric.component): cos \(metric.cosine) rel \(metric.relL2)")
            }
        }
        if let out = env["MIRAGE_PARITY_OUT"] {
            let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            struct Report: Codable { var metrics: [String: [Metric]]; var agreement: [String: [String: Int]] }
            try encoder.encode(Report(metrics: report, agreement: agreement)).write(to: URL(fileURLWithPath: out))
        }
    }

    /// The one end-to-end smoke: the full describe path on the parity images, JSON written for comparison.
    @Test(
        .heavy,
        .enabled(
            if: MirageParity.has("MIRAGE_SOURCE", "MIRAGE_SNAPSHOT", "MIRAGE_IMAGES", "MIRAGE_SMOKE_OUT"),
            "set MIRAGE_SOURCE, MIRAGE_SNAPSHOT, MIRAGE_IMAGES and MIRAGE_SMOKE_OUT"))
    func describeSmoke() throws {
        let env = ProcessInfo.processInfo.environment
        let snapshot = try #require(try Self.snapshot()), images = try #require(env["MIRAGE_IMAGES"]), out = try #require(env["MIRAGE_SMOKE_OUT"])
        let w = try MirageWeights(directory: snapshot)
        w.prepare()
        let pipeline = MiragePipeline(weights: w, tokenizer: try MirageTokenizer(blob: w.tokenizer))
        try FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
        let resident = w.raw.values.reduce(0) { $0 + $1.nbytes } + w.cachedBytes
        var worst = 0
        for name in try FileManager.default.contentsOfDirectory(atPath: images).sorted() where name.hasSuffix(".jpg") || name.hasSuffix(".png") {
            let rgb = try MirageRGB.read(URL(fileURLWithPath: images).appendingPathComponent(name))
            let start = Date()
            Memory.clearCache(); Memory.peakMemory = 0
            let result = try pipeline.describe(rgb: rgb.bytes, width: rgb.width, height: rgb.height, request: MirageRequest())
            worst = max(worst, Memory.peakMemory - resident)
            let record = try JSONSerialization.jsonObject(with: Data(result.json))
            #expect(record is [String: Any])
            try Data(result.json).write(to: URL(fileURLWithPath: out).appendingPathComponent(name + ".json"))
            try Data(result.text).write(to: URL(fileURLWithPath: out).appendingPathComponent(name + ".txt"))
            FileHandle.standardError.write(Data("mirage smoke \(name): \(result.ids.count) tokens, \(Date().timeIntervalSince(start)) s\n".utf8))
        }
        // The declared activation allowance must cover the measured peak above resident weights and derived matrices.
        try Data("{\"resident_bytes\":\(resident),\"activation_peak_bytes\":\(worst)}\n".utf8)
            .write(to: URL(fileURLWithPath: out).appendingPathComponent("memory.json"))
        #expect(worst <= NativeMirage.activationAllowance, "measured activation peak \(worst) bytes")
    }
}
