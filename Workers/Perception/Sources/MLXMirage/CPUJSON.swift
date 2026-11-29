// SPDX-License-Identifier: MIT
import Foundation

/// `whistle::MirageBox`: five float32 values, box corners in the 1000-unit letterbox frame plus the peak score.
public struct MirageBox: Equatable {
    public var x0, y0, x1, y1, score: Float
    public init(x0: Float, y0: Float, x1: Float, y1: Float, score: Float) {
        self.x0 = x0; self.y0 = y0; self.x1 = x1; self.y1 = y1; self.score = score
    }
}

/// `whistle::MirageGrounding` (Engine+0x1b10): object boxes, OCR text-line boxes and strings, the 1000-frame to
/// 0..1000 output scale (sx, sy), the mask grid side R, the image size in pixels and the `object_mask(i)` provider
/// (R*R float32 probabilities, row-major, already 0 outside the box cells).
public struct MirageGrounding {
    public var objects: [MirageBox]
    public var lines: [MirageBox]
    public var strings: [[UInt8]]
    public var sx: Float
    public var sy: Float
    public var maskRes: Int
    public var width: Int
    public var height: Int
    public var mask: ((Int) -> [Float])?

    public init(
        objects: [MirageBox], lines: [MirageBox], strings: [[UInt8]], sx: Float, sy: Float, maskRes: Int,
        width: Int, height: Int, mask: ((Int) -> [Float])?
    ) {
        self.objects = objects; self.lines = lines; self.strings = strings
        self.sx = sx; self.sy = sy; self.maskRes = maskRes; self.width = width; self.height = height; self.mask = mask
    }

    /// Same, with OCR strings as Swift strings (UTF-8).
    public init(
        objects: [MirageBox], lines: [MirageBox], strings: [String], sx: Float, sy: Float, maskRes: Int,
        width: Int, height: Int, mask: ((Int) -> [Float])?
    ) {
        self.init(
            objects: objects, lines: lines, strings: strings.map { Array($0.utf8) }, sx: sx, sy: sy,
            maskRes: maskRes, width: width, height: height, mask: mask)
    }
}

/// `whistle::mirage_json(text, filter, grounding)`: the generated decoder text plus the grounding to the final JSON
/// bytes (scene, objects with boxes/scores/points/masks, regions, text, relations, events, reasoning), including the
/// engine's duplicate suppression (`mirage_suppress`). The output is not re-validated, exactly like the engine.
public func mirageJSON(text input: [UInt8], options f: MirageOptions, grounding g: MirageGrounding) -> [UInt8] {
    var text = input
    var reasoning: [UInt8] = []
    if text.count >= 7, text.starts(with: MirageBytes.think) {
        if let e = MirageBytes.find(text, MirageBytes.thinkEnd, 0) {
            reasoning = MirageBytes.trim(Array(text[7..<max(e, 7)]))
            text = Array(text[(e + 8)...])
        } else {
            reasoning = MirageBytes.trim(Array(text[7...]))
            text = []
        }
    }
    text = MirageBytes.trim(text)
    var scene: [UInt8] = Array("{}".utf8)
    var ents: [MirageEntity] = []
    var later: [[UInt8]] = []
    var pos = 0
    while pos <= text.count {
        let nl = MirageBytes.find(text, [0x0a], pos) ?? text.count
        let line = Array(text[pos..<nl])
        pos = nl + 1
        if line.isEmpty { continue }
        if line[0] == 0x45 { // E
            if let e = MirageEntity.parse(line) { ents.append(e) }
        } else if line.count >= 2, line[0] == 0x53, line[1] == 0x20 { // "S "
            let r = MirageLines.pairs(line, 2, [])
            if r.ok { scene = r.value }
        } else if line.count >= 2, line[1] == 0x20, line[0] == 0x52 || line[0] == 0x54 || line[0] == 0x56 { // R T V
            later.append(line)
        }
    }

    let nobj = g.objects.count
    var dropped = [Bool](repeating: false, count: ents.count)
    var textOff = [Bool](repeating: false, count: g.lines.count)
    if f.nms { (dropped, textOff) = mirageSuppress(&ents, g, f) }

    var objects: [UInt8] = [], regions: [UInt8] = []
    for (i, e) in ents.enumerated() where !dropped[i] {
        let valid = e.refs.filter { $0 >= 0 && $0 < nobj }
        if valid.isEmpty {
            if f.sections[2] {
                if !regions.isEmpty { regions.append(0x2c) }
                regions += Array("{\"id\":\(e.id),\"name\":".utf8) + e.name + MirageLines.traits(e, f, single: true) + [0x7d]
            }
            continue
        }
        if !f.sections[1] { continue }
        for r in valid {
            let b = g.objects[r]
            if !objects.isEmpty { objects.append(0x2c) }
            objects += Array("{\"id\":\(e.id),\"name\":".utf8) + e.name
            if f.fields[0] { objects += Array(",\"bbox\":".utf8) + MirageLines.box(b, g) }
            if f.fields[1] { objects += Array(",\"score\":".utf8) + MirageLines.score(b.score) }
            if f.fields[2] {
                let h: Float = 0.5
                let px = MirageLines.roundAway(Float.minimum((b.x0 + b.x1) * (h * g.sx), 1000))
                let py = MirageLines.roundAway(Float.minimum((b.y0 + b.y1) * (h * g.sy), 1000))
                objects += Array(",\"point\":[\(px),\(py)]".utf8)
            }
            if f.fields[6], let provider = g.mask { objects += MirageMasks.linesMask(b, provider(r), g, f) }
            objects += MirageLines.traits(e, f, single: valid.count == 1) + [0x7d]
        }
    }

    var texts: [UInt8] = [], relations: [UInt8] = [], events: [UInt8] = []
    var usedText = Set<Int>()
    let nlines = g.lines.count, nstr = g.strings.count
    func add(_ buf: inout [UInt8], _ item: [UInt8]) {
        if !buf.isEmpty { buf.append(0x2c) }
        buf += item
    }
    for line in later {
        let kind = line[0]
        let s = Array(line[2...])
        if kind == 0x54 { // T
            if s.first == 0x2a, let idx = MirageLines.regionIndex(s), idx > -1, idx < nlines, textOff[idx] { continue }
            if s.isEmpty { continue }
            if s[0] == 0x2a {
                let hat = MirageBytes.find(s, [0x20, 0x5e], 0) ?? s.count
                guard let idx = MirageLines.regionIndex(s), idx < nlines, idx < nstr, !g.strings[idx].isEmpty else { continue }
                var item = MirageLines.read(g, idx, f)
                if hat < s.count {
                    guard let ref = MirageLines.ref(Array(s[(hat + 2)...])) else { continue }
                    item += Array(",\"on\":".utf8) + ref
                }
                usedText.insert(idx)
                add(&texts, item + [0x7d])
            } else if s[0] == 0x22 {
                guard let end = MirageLines.jsonEnd(s, 0) else { continue }
                var item = Array("{\"string\":".utf8) + s[0..<end]
                if end + 2 <= s.count, s[end] == 0x20, s[end + 1] == 0x5e {
                    guard let ref = MirageLines.ref(Array(s[(end + 2)...])) else { continue }
                    item += Array(",\"on\":".utf8) + ref
                } else if end != s.count {
                    continue
                }
                add(&texts, item + [0x7d])
            }
            continue
        }
        if MirageLines.refsDropped(line, ents, dropped) { continue }
        guard let sp = MirageBytes.find(s, [0x20], 0) else { continue }
        let head = Array(s[0..<sp]), rest = Array(s[(sp + 1)...])
        guard let ref = MirageLines.ref(head) else { continue }
        if kind == 0x52 { // R
            let v = MirageLines.value(rest, 0, [[0x20]])
            guard v.ok, v.end < rest.count, let obj = MirageLines.ref(Array(rest[(v.end + 1)...])) else { continue }
            add(
                &relations,
                Array("{\"subject\":".utf8) + ref + Array(",\"predicate\":".utf8) + v.value
                    + Array(",\"object\":".utf8) + obj + [0x7d])
        } else { // V
            let v = MirageLines.value(rest, 0, [[0x20, 0x3e]])
            guard v.ok else { continue }
            let item = Array("{\"actor\":".utf8) + ref + Array(",\"action\":".utf8) + v.value
            if v.end == rest.count {
                add(&events, item + [0x7d])
            } else if v.end + 2 <= rest.count, rest[v.end] == 0x20, rest[v.end + 1] == 0x3e {
                guard let target = MirageLines.ref(Array(rest[(v.end + 2)...])) else { continue }
                add(&events, item + Array(",\"target\":".utf8) + target + [0x7d])
            }
        }
    }
    for j in 0..<min(nlines, nstr) where !g.strings[j].isEmpty && !textOff[j] && !usedText.contains(j) {
        add(&texts, MirageLines.read(g, j, f) + [0x7d])
    }

    let lists: [[UInt8]?] = [nil, objects, regions, texts, relations, events, nil]
    var out: [UInt8] = [0x7b]
    if f.sections[0] { out += MirageLines.string(Array("scene".utf8)) + [0x3a] + scene }
    for i in 1..<7 where f.sections[i] {
        if out.count >= 2 { out.append(0x2c) }
        out += MirageLines.string(Array(MirageOptions.sectionNames[i].utf8)) + [0x3a]
        if i == 6 {
            out += reasoning.isEmpty ? Array("null".utf8) : MirageLines.string(reasoning)
        } else {
            out += [0x5b] + lists[i]! + [0x5d]
        }
    }
    out.append(0x7d)
    return out
}

/// `whistle::MirageEntity` (0x80 bytes): id, name/count/position/traits as JSON value text, refs.
struct MirageEntity {
    var id = 0
    var name: [UInt8] = []
    var count: [UInt8] = []
    var position: [UInt8] = []
    var traits: [UInt8] = []
    var refs: [Int] = []

    static let terms: [[UInt8]] = [[0x20, 0x23], [0x20, 0x40], [0x20, 0x2a], [0x20, 0x7b]] // " #" " @" " *" " {"

    /// The E-line parser inside `mirage_json` (+0x2e0..+0xa30).
    static func parse(_ line: [UInt8]) -> MirageEntity? {
        var e = MirageEntity()
        let tok: [UInt8], rest: [UInt8]
        if let sp = MirageBytes.find(line, [0x20], 0) {
            tok = Array(line[1..<sp]); rest = Array(line[(sp + 1)...])
        } else {
            tok = Array(line[1...]); rest = []
        }
        guard (1...9).contains(tok.count), MirageBytes.allDigits(tok) else { return nil }
        e.id = MirageBytes.atoi(tok)
        let first = MirageLines.value(rest, 0, terms)
        guard first.ok else { return nil }
        e.name = first.value
        var pos = first.end
        let n = rest.count
        while pos < n {
            let m0 = rest[pos], m1: UInt8 = pos + 1 < n ? rest[pos + 1] : 0
            guard m0 == 0x20 else { return nil }
            switch m1 {
            case 0x23, 0x40:
                let v = MirageLines.value(rest, pos + 2, terms)
                guard v.ok else { return nil }
                pos = v.end
                if m1 == 0x23 { e.count = v.value } else { e.position = v.value }
            case 0x2a:
                let start = pos + 2
                var end = n
                for t in terms { if let f = MirageBytes.find(rest, t, start) { end = min(end, f) } }
                let refs = start <= end ? Array(rest[start..<end]) : []
                var k = 0
                while k <= refs.count {
                    let c = MirageBytes.find(refs, [0x2c], k) ?? refs.count
                    let t = Array(refs[k..<c])
                    guard (1...4).contains(t.count), MirageBytes.allDigits(t) else { return nil }
                    e.refs.append(MirageBytes.atoi(t))
                    k = c + 1
                }
                pos = end
            case 0x7b:
                let r = MirageLines.pairs(rest, pos + 2, [0x7d])
                guard r.ok else { return nil }
                e.traits = r.value
                pos = r.end
            default:
                return nil
            }
        }
        return e
    }
}

/// `mirage_suppress` (inlined in mirage_json +0xecc..+0x1838): greedy class-aware (or agnostic) NMS over the entity
/// boxes and the OCR lines, score descending. Returns (dropped entities, suppressed OCR lines); refs are edited in place.
func mirageSuppress(_ ents: inout [MirageEntity], _ g: MirageGrounding, _ f: MirageOptions) -> ([Bool], [Bool]) {
    struct Candidate { let score: Float; let entity: Int; let box: Int; let rect: MirageBox; let name: [UInt8]; let order: Int }
    let nobj = g.objects.count
    var cands: [Candidate] = []
    for (i, e) in ents.enumerated() {
        for r in e.refs where r >= 0 && r < nobj {
            cands.append(Candidate(score: g.objects[r].score, entity: i, box: r, rect: g.objects[r], name: e.name, order: cands.count))
        }
    }
    for (j, line) in g.lines.enumerated() {
        cands.append(Candidate(score: line.score, entity: -1, box: j, rect: line, name: [], order: cands.count))
    }
    cands.sort { $0.score > $1.score || (!($1.score > $0.score) && $0.order < $1.order) } // stable, score descending
    var dropped = [Bool](repeating: false, count: ents.count)
    var textOff = [Bool](repeating: false, count: g.lines.count)
    var kept: [Candidate] = []
    for c in cands {
        var suppressed = false
        for k in kept {
            if !f.agnosticNMS && k.name != c.name { continue }
            if mirageIoU(c.rect, k.rect) >= f.iou { suppressed = true; break }
        }
        if !suppressed { kept.append(c); continue }
        if c.entity >= 0 {
            ents[c.entity].refs.removeAll { $0 == c.box }
            let valid = ents[c.entity].refs.filter { $0 > -1 && $0 < nobj }.count
            dropped[c.entity] = valid == 0
        } else {
            textOff[c.box] = true
        }
    }
    return (dropped, textOff)
}

/// IoU exactly as `mirage_suppress` (mirage_json +0x1450 / +0x156c): `union = fma(kh, kw, c_area) - inter`.
func mirageIoU(_ c: MirageBox, _ k: MirageBox) -> Float {
    let carea = (c.y1 - c.y0) * (c.x1 - c.x0)
    let iw = max(min(k.x1, c.x1) - max(c.x0, k.x0), 0)
    let ih = max(min(k.y1, c.y1) - max(c.y0, k.y0), 0)
    let inter = ih * iw
    let union = carea.addingProduct(k.y1 - k.y0, k.x1 - k.x0) - inter
    return union > 0 ? inter / union : 0
}

/// The `lines_*` helpers of the engine's JSON writer.
enum MirageLines {
    /// `lines_string` (0xbd8d4): JSON quoting of raw bytes.
    static func string(_ v: [UInt8]) -> [UInt8] {
        var out: [UInt8] = [0x22]
        out.reserveCapacity(v.count + 2)
        for c in v {
            switch c {
            case 0x22: out += [0x5c, 0x22]
            case 0x5c: out += [0x5c, 0x5c]
            case 0x08: out += [0x5c, 0x62]
            case 0x0c: out += [0x5c, 0x66]
            case 0x0a: out += [0x5c, 0x6e]
            case 0x0d: out += [0x5c, 0x72]
            case 0x09: out += [0x5c, 0x74]
            case 0..<0x20: out += Array(String(format: "\\u%04x", Int(c)).utf8)
            default: out.append(c)
            }
        }
        out.append(0x22)
        return out
    }

    static func digitsEnd(_ v: [UInt8], _ start: Int) -> Int {
        var i = start
        while i < v.count, v[i] >= 0x30, v[i] <= 0x39 { i += 1 }
        return i
    }

    /// `lines_literal` (0xbdd90): true, false, null or a strict JSON number.
    static func literal(_ v: [UInt8]) -> Bool {
        if v == Array("true".utf8) || v == Array("false".utf8) || v == Array("null".utf8) { return true }
        let n = v.count
        let i = n > 0 && v[0] == 0x2d ? 1 : 0
        var j: Int
        if i < n, v[i] == 0x30 {
            j = i + 1
        } else {
            j = digitsEnd(v, i)
            if j <= i { return false }
        }
        if j < n, v[j] == 0x2e {
            let k = digitsEnd(v, j + 1)
            if k <= j + 1 { return false }
            j = k
        }
        if j < n, v[j] | 0x20 == 0x65 {
            var k = j + 1
            if k < n, v[k] == 0x2b || v[k] == 0x2d { k += 1 }
            if k >= n { return false }
            let m = digitsEnd(v, k)
            if m <= k { return false }
            j = m
        }
        return j == n
    }

    /// `lines_json_end` (0x8d2f8): index after the JSON string/object/array starting at pos, nil if unterminated.
    static func jsonEnd(_ s: [UInt8], _ pos: Int) -> Int? {
        let n = s.count
        guard pos < n else { return nil }
        let c = s[pos]
        if c == 0x22 {
            var i = pos + 1
            while i < n {
                if s[i] == 0x5c { i += 2; continue }
                if s[i] == 0x22 { return i + 1 }
                i += 1
            }
            return nil
        }
        guard c == 0x7b || c == 0x5b else { return nil }
        var depth = 0
        var i = pos
        while i < n {
            let c = s[i]
            if c == 0x22 {
                guard let e = jsonEnd(s, i) else { return nil }
                i = e - 1
            } else if c & 0xdf == 0x5d {
                depth -= 1
                if depth == 0 { return i + 1 }
            } else if c & 0xdf == 0x5b {
                depth += 1
            }
            i += 1
        }
        return nil
    }

    /// `lines_value<N>` (0xbe0c4 / 0xbdaf4): a JSON value verbatim, or the text up to the first terminator as a literal
    /// or a quoted string.
    static func value(_ s: [UInt8], _ pos: Int, _ terms: [[UInt8]]) -> (ok: Bool, end: Int, value: [UInt8]) {
        let n = s.count
        if pos < n, s[pos] == 0x22 || s[pos] == 0x7b || s[pos] == 0x5b {
            guard let e = jsonEnd(s, pos) else { return (false, pos, []) }
            return (true, e, Array(s[pos..<e]))
        }
        var end = n
        for t in terms { if let f = MirageBytes.find(s, t, pos) { end = min(end, f) } }
        let v = pos <= end ? Array(s[pos..<end]) : []
        return (true, max(end, pos), literal(v) ? v : string(v))
    }

    /// `lines_pairs` (0xbc6f8): `k=v; k=v` up to `end` -> a JSON object.
    static func pairs(_ s: [UInt8], _ start: Int, _ end: [UInt8]) -> (ok: Bool, end: Int, value: [UInt8]) {
        var out: [UInt8] = [0x7b]
        var first = true
        let n = s.count
        var pos = start
        while true {
            if pos >= n {
                if end.isEmpty { out.append(0x7d); return (true, pos, out) }
                return (false, pos, [])
            }
            if !end.isEmpty, MirageBytes.startsWith(s, end, pos) {
                out.append(0x7d)
                return (true, pos + end.count, out)
            }
            if s[pos] == 0x7b || s[pos] == 0x5b { return (false, pos, []) }
            let k = value(s, pos, [[0x3d]])
            pos = k.end
            guard k.ok, pos + 1 <= n, s[pos] == 0x3d else { return (false, pos, []) }
            var key = k.value
            if key.first != 0x22 { key = [0x22] + key + [0x22] }
            if !first { out.append(0x2c) }
            out += key + [0x3a]
            pos += 1
            if pos < n, s[pos] == 0x22 || s[pos] == 0x7b || s[pos] == 0x5b {
                guard let e = jsonEnd(s, pos) else { return (false, pos, []) }
                out += s[pos..<e]
                pos = e
            } else {
                var vend = n
                if let f = MirageBytes.find(s, [0x3b, 0x20], pos) { vend = min(vend, f) }
                if !end.isEmpty, let f = MirageBytes.find(s, end, pos) { vend = min(vend, f) }
                let v = Array(s[pos..<vend])
                out += literal(v) ? v : string(v)
                pos = vend
            }
            first = false
            if pos + 2 <= n, s[pos] == 0x3b, s[pos + 1] == 0x20 { pos += 2 }
        }
    }

    /// `lines_ref` (0xc8e1c): 1..9 digits -> the decimal without leading zeros.
    static func ref(_ t: [UInt8]) -> [UInt8]? {
        guard (1...9).contains(t.count), MirageBytes.allDigits(t) else { return nil }
        return Array(String(MirageBytes.atoi(t)).utf8)
    }

    /// `lines_region_index` (0xbcfd4): s[1 ..< find(" ^")] must be 1..4 digits.
    static func regionIndex(_ s: [UInt8]) -> Int? {
        let end = MirageBytes.find(s, [0x20, 0x5e], 0) ?? s.count
        guard end >= 1 else { return nil }
        let tok = Array(s[1..<end])
        guard (1...4).contains(tok.count), MirageBytes.allDigits(tok) else { return nil }
        return MirageBytes.atoi(tok)
    }

    /// `fcvtas` to a C int: round half away from zero, saturating, NaN -> 0.
    static func roundAway(_ x: Float) -> Int {
        if x.isNaN { return 0 }
        let r = x.rounded(.toNearestOrAwayFromZero)
        if r >= 2147483648.0 { return 2147483647 }
        if r <= -2147483648.0 { return -2147483648 }
        return Int(r)
    }

    /// `min(v * s, 1000)` rounded (lines_box / point helpers; fminnm).
    static func coord(_ v: Float, _ s: Float) -> Int { roundAway(Float.minimum(v * s, 1000)) }

    /// `lines_box` (0xbf93c).
    static func box(_ b: MirageBox, _ g: MirageGrounding) -> [UInt8] {
        Array("[\(coord(b.x0, g.sx)),\(coord(b.y0, g.sy)),\(coord(b.x1, g.sx)),\(coord(b.y1, g.sy))]".utf8)
    }

    /// `snprintf("%.3f", (double)score)`.
    static func score(_ s: Float) -> [UInt8] { Array(String(format: "%.3f", Double(s)).utf8) }

    /// `lines_read` (0xbd738): an OCR line without the closing brace.
    static func read(_ g: MirageGrounding, _ j: Int, _ f: MirageOptions) -> [UInt8] {
        var out = Array("{\"string\":".utf8) + string(g.strings[j])
        if f.fields[0] { out += Array(",\"bbox\":".utf8) + box(g.lines[j], g) }
        if f.fields[1] { out += Array(",\"score\":".utf8) + score(g.lines[j].score) }
        return out
    }

    /// `lines_traits` (0xbf694): count (single box only), position, description.
    static func traits(_ e: MirageEntity, _ f: MirageOptions, single: Bool) -> [UInt8] {
        var out: [UInt8] = []
        if single, !e.count.isEmpty, f.fields[5] { out += Array(",\"count\":".utf8) + e.count }
        if !e.position.isEmpty, f.fields[3] { out += Array(",\"position\":".utf8) + e.position }
        if !e.traits.isEmpty, f.fields[4] { out += Array(",\"description\":".utf8) + e.traits }
        return out
    }

    /// `mirage_json::$_1` (0xbd1b4): an R/V line naming a dropped entity id as subject/actor or object/target is skipped.
    static func refsDropped(_ line: [UInt8], _ ents: [MirageEntity], _ dropped: [Bool]) -> Bool {
        let s = Array(line[2...])
        func matches(_ t: [UInt8], _ id: Int) -> Bool { (1...9).contains(t.count) && MirageBytes.allDigits(t) && MirageBytes.atoi(t) == id }
        for (i, e) in ents.enumerated() where dropped[i] {
            let sp = MirageBytes.find(s, [0x20], 0)
            let first = sp.map { Array(s[0..<$0]) } ?? s
            if matches(first, e.id) { return true }
            let tail: [UInt8]
            if line[0] == 0x52 {
                guard let p = MirageBytes.rfind(s, [0x20]) else { continue }
                tail = Array(s[(p + 1)...])
            } else {
                guard let p = MirageBytes.find(s, [0x20, 0x3e], 0), p + 2 <= s.count else { continue }
                tail = Array(s[(p + 2)...])
            }
            if matches(tail, e.id) { return true }
        }
        return false
    }
}

/// Byte-string helpers (the engine works on UTF-8 `std::string`).
enum MirageBytes {
    static let think: [UInt8] = Array("<think>".utf8)
    static let thinkEnd: [UInt8] = Array("</think>".utf8)

    static func find(_ s: [UInt8], _ pat: [UInt8], _ from: Int) -> Int? {
        let n = s.count, m = pat.count
        guard from >= 0, from <= n else { return nil }
        if m == 0 { return from }
        guard n >= m else { return nil }
        var i = from
        let first = pat[0]
        while i + m <= n {
            if s[i] == first {
                var j = 1
                while j < m, s[i + j] == pat[j] { j += 1 }
                if j == m { return i }
            }
            i += 1
        }
        return nil
    }

    static func rfind(_ s: [UInt8], _ pat: [UInt8]) -> Int? {
        let n = s.count, m = pat.count
        guard n >= m else { return nil }
        var i = n - m
        while i >= 0 {
            if Array(s[i..<(i + m)]) == pat { return i }
            i -= 1
        }
        return nil
    }

    static func startsWith(_ s: [UInt8], _ pat: [UInt8], _ at: Int) -> Bool {
        guard at >= 0, at + pat.count <= s.count else { return false }
        for k in 0..<pat.count where s[at + k] != pat[k] { return false }
        return true
    }

    static func contains(_ s: [UInt8], _ pat: [UInt8]) -> Bool { find(s, pat, 0) != nil }

    static func trim(_ s: [UInt8]) -> [UInt8] {
        func ws(_ c: UInt8) -> Bool { c == 0x20 || c == 0x09 || c == 0x0a || c == 0x0d }
        var i = 0, j = s.count
        while i < j, ws(s[i]) { i += 1 }
        while j > i, ws(s[j - 1]) { j -= 1 }
        return Array(s[i..<j])
    }

    static func allDigits(_ t: [UInt8]) -> Bool { t.allSatisfy { $0 >= 0x30 && $0 <= 0x39 } }

    /// `atoi` on at most 9 digits (never overflows).
    static func atoi(_ t: [UInt8]) -> Int { t.reduce(0) { $0 * 10 + Int($1 - 0x30) } }
}
