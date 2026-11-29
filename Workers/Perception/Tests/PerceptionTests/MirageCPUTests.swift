// SPDX-License-Identifier: MIT
import Foundation
import Testing
@testable import MLXMirage

/// Fast checks of Mirage's CPU code (options, JSON assembly, masks, tokenizer rendering, keyword trie, generation
/// control, peaks, resize/letterbox, CTC) against fixtures made by the verified NumPy references of the Cactus engine
/// (themselves byte-identical to the engine on its captures; method in models/mirage/log/001-port.md). No MLX, no weights.
struct MirageCPUTests {
    // MARK: fixtures

    static func fixtureDirectory() throws -> URL {
        let root = try #require(Bundle.module.resourceURL)
        return root.appendingPathComponent("Fixtures/mirage")
    }

    static func data(_ name: String) throws -> Data {
        try Data(contentsOf: try fixtureDirectory().appendingPathComponent(name))
    }

    static func json<V>(_ name: String, _ type: V.Type = V.self) throws -> V {
        try cast(try JSONSerialization.jsonObject(with: try data(name)), V.self)
    }

    // MARK: decoding helpers

    static func bytes(hex: String) -> [UInt8] {
        var out: [UInt8] = []
        out.reserveCapacity(hex.utf8.count / 2)
        var high: UInt8 = 0, odd = false
        for c in hex.utf8 {
            let v: UInt8 = c <= 0x39 ? c - 0x30 : (c | 0x20) - 0x61 + 10
            if odd { out.append(high << 4 | v) } else { high = v }
            odd.toggle()
        }
        return out
    }

    static func floats(_ b: [UInt8]) -> [Float] {
        stride(from: 0, to: b.count - 3, by: 4).map {
            Float(bitPattern: UInt32(b[$0]) | UInt32(b[$0 + 1]) << 8 | UInt32(b[$0 + 2]) << 16 | UInt32(b[$0 + 3]) << 24)
        }
    }

    static func floats(hex: String) -> [Float] { floats(bytes(hex: hex)) }

    static func boxes(hex: String) -> [MirageBox] {
        let f = floats(hex: hex)
        return stride(from: 0, to: f.count - 4, by: 5).map { MirageBox(x0: f[$0], y0: f[$0 + 1], x1: f[$0 + 2], y1: f[$0 + 3], score: f[$0 + 4]) }
    }

    // MARK: typed fixture access (no force casts)

    typealias Fixture = [String: Any]

    /// A typed fixture value; a malformed fixture fails the test instead of trapping.
    static func cast<V>(_ value: Any?, _ type: V.Type = V.self) throws -> V {
        try #require(value as? V, "fixture value is not \(V.self)")
    }

    static func value<V>(_ d: Fixture, _ key: String, _ type: V.Type = V.self) throws -> V { try cast(d[key], V.self) }
    static func string(_ d: Fixture, _ key: String) throws -> String { try value(d, key, String.self) }
    static func int(_ d: Fixture, _ key: String) throws -> Int { try value(d, key, Int.self) }
    static func double(_ d: Fixture, _ key: String) throws -> Double { try value(d, key, Double.self) }
    static func bool(_ d: Fixture, _ key: String) throws -> Bool { try value(d, key, Bool.self) }
    static func object(_ d: Fixture, _ key: String) throws -> Fixture { try value(d, key, Fixture.self) }
    static func list(_ d: Fixture, _ key: String) throws -> [Fixture] { try value(d, key, [Fixture].self) }
    static func hex(_ d: Fixture, _ key: String) throws -> [UInt8] { bytes(hex: try string(d, key)) }
    static func base64(_ d: Fixture, _ key: String) throws -> [UInt8] {
        [UInt8](try #require(Data(base64Encoded: try string(d, key))))
    }

    static func bits(_ any: Any?) -> Float { Float(bitPattern: UInt32((any as? NSNumber)?.uint32Value ?? 0)) }

    static func ints(_ any: Any?) -> [Int] { (any as? [Any] ?? []).map { ($0 as? NSNumber)?.intValue ?? -1 } }

    static func bools(_ any: Any?) -> [Bool] { (any as? [Any] ?? []).map { ($0 as? NSNumber)?.boolValue ?? false } }

    /// A captured `mirage_json` call: text, filter, grounding with a mask provider, expected engine bytes.
    static func call(_ c: Fixture, mask: @escaping (Int, MirageBox) -> [Float]?) throws
        -> (text: [UInt8], options: MirageOptions, grounding: MirageGrounding, expected: [UInt8])
    {
        let objects = boxes(hex: try string(c, "objects"))
        let grounding = MirageGrounding(
            objects: objects, lines: boxes(hex: try string(c, "lines")),
            strings: try value(c, "strings", [String].self).map { bytes(hex: $0) }, sx: bits(c["sx"]), sy: bits(c["sy"]),
            maskRes: try int(c, "mask_res"), width: try int(c, "width"), height: try int(c, "height"),
            mask: (c["has_mask_fn"] as? Bool ?? true) ? { i in mask(i, objects[i]) ?? [] } : nil)
        let options = try MirageOptions(filterBytes: try hex(c, "filter"))
        return (try hex(c, "text"), options, grounding, try hex(c, "expected"))
    }

    static func describe(_ b: [UInt8]) -> String { String(decoding: b, as: UTF8.self) }

    // MARK: options and JSON

    @Test func outputCallsAreByteIdentical() throws {
        let calls = try Self.json("output-calls.json", [Fixture].self)
        let cells = Self.floats([UInt8](try Self.data("mask-cells.f32")))
        #expect(calls.count >= 9)
        for c in calls {
            let table = c["mask_cells"] as? [String: [Int]] ?? [:]
            let call = try Self.call(c) { index, box in
                guard let slot = table[String(index)] else { return nil }
                let selected = MirageGrid.maskCells(box)
                guard selected.count == slot[1], slot[0] >= 0 else { return nil }
                var m = [Float](repeating: 0, count: 128 * 128)
                for (k, cell) in selected.enumerated() { m[cell] = cells[slot[0] + k] }
                return m
            }
            let name = try Self.string(c, "name")
            let parsed = try MirageOptions(json: Data(try Self.string(c, "options").utf8))
            #expect(parsed == call.options, "\(name) options")
            let out = mirageJSON(text: call.text, options: call.options, grounding: call.grounding)
            #expect(out == call.expected, "\(name): \(Self.describe(out).prefix(300))")
        }
    }

    @Test func optionsMatchTheEngineMessagesAndDefaults() throws {
        let cases = try Self.json("options.json", [Fixture].self)
        for c in cases {
            let text = try Self.string(c, "json")
            if let message = c["error"] as? String {
                do {
                    _ = try MirageOptions(json: Data(text.utf8))
                    Issue.record("\(text) should fail with \(message)")
                } catch let e as MirageError {
                    #expect(e.description == message, "\(text)")
                }
                continue
            }
            let f = try Self.object(c, "filter")
            let o = try MirageOptions(json: Data(text.utf8))
            var want = MirageOptions()
            want.sections = Self.bools(f["sections"])
            want.fields = Self.bools(f["fields"])
            want.maskFormat = try Self.int(f, "mask_format")
            want.conf = Self.bits(f["conf"])
            want.textConf = Self.bits(f["text_conf"])
            want.maxObjects = try Self.int(f, "max_objects")
            want.maxTextLines = try Self.int(f, "max_text_lines")
            want.iou = Self.bits(f["iou"])
            want.keywordBias = Self.bits(f["keyword_bias"])
            want.maskThreshold = Self.bits(f["mask_threshold"])
            want.maskTolerance = Self.bits(f["mask_tolerance"])
            want.nms = try Self.bool(f, "nms")
            want.agnosticNMS = try Self.bool(f, "agnostic_nms")
            want.maxTokens = try Self.int(f, "max_tokens")
            #expect(o == want, "\(text)")
            #expect(o.conf.bitPattern == want.conf.bitPattern && o.maskTolerance.bitPattern == want.maskTolerance.bitPattern, "\(text)")
        }
        #expect(MirageOptions() == (try MirageOptions(json: Data())))
    }

    // MARK: tokenizer, trie, generation

    @Test func syntheticTokenizerRendersEncodesAndReplays() throws {
        let fx = try Self.json("tokenizer-synthetic.json", Fixture.self)
        let tk = try MirageTokenizer(blob: Data(try Self.base64(fx, "blob")))
        let ids = Self.ints(fx["piece_ids"])
        let pieces = try Self.value(fx, "pieces", [[String]].self)
        for (i, id) in ids.enumerated() {
            for kind in 0..<3 { #expect(tk.piece(id, kind: kind).bytes == Self.bytes(hex: pieces[i][kind]), "piece \(id) kind \(kind)") }
        }
        for e in try Self.list(fx, "encode") {
            let text = try Self.string(e, "text")
            #expect(tk.encode(text) == Self.ints(e["ids"]), "encode \(text)")
        }
        let trieFx = try Self.object(fx, "trie")
        let trie = MirageKeywordTrie(tokenizer: tk, keywords: try Self.string(trieFx, "keywords"))
        let wantTrie = try Self.trie(trieFx["nodes"])
        #expect(trie == wantTrie)

        let plan = try Self.value(fx, "plan", [[[Double]]].self)
        let fill = Float(try Self.double(fx, "fill"))
        for run in try Self.list(fx, "runs") {
            var options = MirageOptions()
            options.maxTokens = try Self.int(run, "max_tokens")
            options.sections = Self.bools(run["sections"]) + [true]
            var fed: [Int] = []
            var k = 0
            let result = try mirageGenerate(
                options: options, language: 3, detections: try Self.int(run, "detections"), regions: 0,
                tokenizer: tk, trie: MirageKeywordTrie()
            ) { tok in
                fed.append(tok)
                var lg = [Float](repeating: fill, count: MirageVocab.size)
                if k < plan.count { for p in plan[k] { lg[Int(p[0])] = Float(p[1]) } } else { lg[MirageVocab.eos] = 1e9 }
                k += 1
                return lg
            }
            let variant = String(describing: run["variant"] ?? "")
            #expect(result.ids == Self.ints(run["ids"]), "\(variant)")
            #expect(result.text == (try Self.hex(run, "text")), "\(variant)")
            let pyFed = Self.ints(run["fed"])
            #expect(pyFed.starts(with: fed) && pyFed.count - fed.count <= 1, "\(variant) fed")
        }
    }

    static func trie(_ any: Any?) throws -> MirageKeywordTrie {
        let nodes = try cast(any, [Fixture].self)
        return MirageKeywordTrie(
            children: try nodes.map { try value($0, "children", [[Int]].self).map { (token: $0[0], child: $0[1]) } },
            link: try nodes.map { try int($0, "link") }, depth: try nodes.map { try int($0, "depth") },
            terminal: try nodes.map { try int($0, "term") != 0 }, start: try nodes.map { try int($0, "start") != 0 })
    }

    @Test func engineTrieBiasMatchesTheReference() throws {
        let fx = try Self.json("trie-engine.json", Fixture.self)
        let trie = try Self.trie(fx["nodes"])
        #expect(trie.nodeCount == 57)
        for c in try Self.list(fx, "bias") {
            let toks = Self.ints(c["tokens"])
            var lg = [Float](repeating: 0, count: MirageVocab.size)
            for (t, b) in zip(toks, try Self.value(c, "before", [Any].self)) { lg[t] = Self.bits(b) }
            let next = trie.bias(
                &lg, node: try Self.int(c, "node"), boundary: try Self.int(c, "boundary") != 0, weight: Float(try Self.double(c, "weight")))
            for (t, a) in zip(toks, try Self.value(c, "after", [Any].self)) {
                #expect(lg[t].bitPattern == Self.bits(a).bitPattern, "token \(t)")
            }
            var want: [Int: Int] = [:]
            for (key, node) in try Self.value(c, "next", [String: Int].self) { want[Int(key) ?? -1] = node }
            #expect(next == want)
        }
    }

    @Test func loopGuardAndChoiceRules() {
        var g = MirageLoopGuard(mode: 5)
        #expect(g.feed(Array("<thi".utf8)) == .go)
        #expect(g.feed(Array("nk>x</think>".utf8)) == .go)
        #expect(g.feed(Array("S a=b\nE1 dog *0\n".utf8)) == .go)
        #expect(g.feed(Array("E2 dog *1\n".utf8)) == .go) // other refs: another key
        #expect(g.feed(Array("E3 dog *0\n".utf8)) == .repeated) // same line but the entity number
        var s = MirageLoopGuard(mode: mirageGuardMode([true, true, false, false, false, false, true]))
        #expect(s.feed(Array("E1 x *0\nR".utf8)) == .beyondSections)
        #expect(mirageGuardMode([false, false, false, false, false, false, true]) == -1)
        var lg = [Float](repeating: 0, count: MirageVocab.size)
        lg[8195] = 9
        lg[8203 + 3] = 2
        lg[8267] = 2
        lg[40] = 1
        #expect(mirageConstrainedArgmax(lg, detections: 3, regions: 1) == 8267)
        #expect(mirageConstrainedArgmax(lg, detections: 4, regions: 0) == 8206)
        #expect(mirageConstrainedArgmax(lg, detections: 0, regions: 0) == 40)
        #expect((try? MirageVocab.languageIndex("pl")) == 7 && (try? MirageVocab.languageIndex(nil)) == 0)
        #expect(throws: MirageError.self) { try MirageVocab.languageIndex("xx") }
    }

    // MARK: heads and images

    @Test func syntheticPeaksMatchTheReference() throws {
        let fx = try Self.json("peaks-synthetic.json", Fixture.self)
        let bg = try Self.value(fx, "background", [Any].self).map { Self.bits($0) }
        var dense = [Float](repeating: 0, count: 4096 * 10)
        for i in 0..<4096 {
            dense[i * 10] = bg[0]
            dense[i * 10 + 1] = bg[1]
        }
        for cell in try Self.value(fx, "cells", [[Any]].self) {
            let i = try Self.cast(cell.first, Int.self)
            for (k, v) in Self.floats(hex: try Self.cast(cell.last, String.self)).enumerated() { dense[i * 10 + k] = v }
        }
        for c in try Self.list(fx, "cases") {
            let kind = try Self.int(c, "kind"), maxCount = try Self.int(c, "max")
            let got = MirageGrid.peaks(
                dense: dense, kind: kind, maxCount: maxCount, conf: Self.bits(c["conf"]),
                contentHeight: try Self.int(c, "content_height"), contentWidth: try Self.int(c, "content_width"))
            let want = Self.boxes(hex: try Self.string(c, "boxes"))
            #expect(got.count == want.count)
            #expect(
                zip(got, want).allSatisfy { a, b in
                    [a.x0, a.y0, a.x1, a.y1, a.score].map(\.bitPattern) == [b.x0, b.y0, b.x1, b.y1, b.score].map(\.bitPattern)
                }, "\(kind) \(maxCount)")
        }
    }

    static func fnv(_ b: [UInt8]) -> String {
        var h: UInt64 = 0xcbf2_9ce4_8422_2325
        for c in b { h = (h ^ UInt64(c)) &* 0x100_0000_01b3 }
        return String(format: "%016llx", h)
    }

    @Test func resizeAndLetterboxAreByteExact() throws {
        let fx = try Self.json("image.json", Fixture.self)
        for c in try Self.list(fx, "resize") {
            let (w, h) = (try Self.int(c, "width"), try Self.int(c, "height"))
            let (dw, dh) = (try Self.int(c, "to_width"), try Self.int(c, "to_height"))
            let out = MirageImage.resize(
                try Self.base64(c, "src"), width: w, height: h, toWidth: dw, toHeight: dh, down: try Self.bool(c, "down"))
            #expect(Self.fnv(out) == (try Self.string(c, "out")), "\(w)x\(h) -> \(dw)x\(dh)")
        }
        for l in try Self.value(fx, "letterbox", [[Int]].self) {
            let s = MirageImage.letterboxSize(width: l[0], height: l[1])
            #expect(s.width == l[2] && s.height == l[3], "\(l)")
        }
        let cv = try Self.object(fx, "canvas")
        let lb = MirageImage.canvas(rgb: try Self.base64(cv, "src"), width: try Self.int(cv, "width"), height: try Self.int(cv, "height"))
        let (newWidth, newHeight) = (try Self.int(cv, "new_width"), try Self.int(cv, "new_height"))
        #expect(lb.width == newWidth && lb.height == newHeight)
        #expect(Self.fnv(lb.canvas) == (try Self.string(cv, "fnv")))
    }

    @Test func readerWindowsAndCTCMatchInvoice() throws {
        let fx = try Self.json("ctc-invoice.json", Fixture.self)
        let table = Self.ints(fx["table"])
        let widths = Self.ints(fx["widths"])
        let windows = try Self.list(fx, "windows")
        let lineIds = try Self.value(fx, "ids", [Any].self)
        let strings = try Self.value(fx, "strings", [String].self)
        var k = 0
        for (line, width) in widths.enumerated() {
            let crop = [UInt8](repeating: 9, count: 48 * width * 3)
            let split = MirageGrid.readerWindows(crop: crop, width: width)
            var ids: [Int] = []
            for w in split {
                let want = windows[k]
                k += 1
                let (wantLine, wantOffset) = (try Self.int(want, "line"), try Self.int(want, "offset"))
                #expect(wantLine == line && wantOffset == w.offset)
                let n = min(width - w.offset, 320)
                #expect(w.buffer[3 * (n - 1)] == 9 && (n == 320 || w.buffer[3 * n] == 127))
                // logits whose argmax is the reference id on the frames it kept and blank elsewhere
                let wantIds = Self.ints(want["ids"])
                let start = w.offset == 0 ? 0 : 12
                var lg = [Float](repeating: 0, count: 80 * 307)
                for t in 0..<80 {
                    let j = t - start
                    lg[t * 307 + (j >= 0 && j < wantIds.count ? wantIds[j] : 0)] = 1
                }
                let got = MirageGrid.windowIds(logits: lg, offset: w.offset, width: width)
                let wantDone = try Self.bool(want, "done")
                #expect(got.ids == wantIds && got.done == wantDone)
                ids += got.ids
            }
            #expect(ids == Self.ints(lineIds[line]))
            #expect(MirageGrid.ctc(ids: ids, table: table) == strings[line])
        }
        #expect(k == windows.count)
    }

    @Test func boxCellConventions() {
        let box = MirageBox(x0: 100.4, y0: 200.5, x1: 299.6, y1: 400.5, score: 0.9)
        let c = MirageGrid.boxCells(box, grid: 64)
        #expect(c.cx == 12 && c.cy == 19)
        let cells = MirageGrid.maskCells(box)
        #expect(cells.count == Set(cells).count && cells == cells.sorted())
        let top = MirageGrid.boxCells(box, grid: 16)
        #expect(MirageGrid.poolCells(box, contentMask: [UInt8](repeating: 0, count: 256)) == [top.cy * 16 + top.cx])
        #expect(MirageGrid.fourier(box).count == 64)
        #expect(MirageGrid.fourierBase * 4 == Float(bitPattern: 0x3c4d_e32f))
    }
}
