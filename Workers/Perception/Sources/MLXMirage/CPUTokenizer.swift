// SPDX-License-Identifier: MIT
import Foundation

/// Mirage's vocabulary layout (8299 rows): [0, 8192) SentencePiece pieces, [8192, 8203) language tags,
/// [8203, 8267) detection references 0..63, [8267, 8299) region references 0..31.
public enum MirageVocab {
    public static let text = 8192, languages = 11, detections = 64, regions = 32
    public static let size = text + languages + detections + regions
    public static let bos = 2, eos = 1
    public static let detectionBase = text + languages
    public static let regionBase = text + languages + detections
    /// The engine's language list (Engine+0x2398); token 8192 + index is the language tag.
    public static let languageCodes = ["en", "es", "fr", "pt", "de", "it", "nl", "pl", "ru", "ar", "zh"]

    /// `cactus_describe` language lookup: nil or "" -> "en" (0); unknown -> "unsupported language: xx".
    public static func languageIndex(_ code: String?) throws -> Int {
        guard let code, !code.isEmpty else { return 0 }
        guard let i = languageCodes.firstIndex(of: code) else { throw MirageError("unsupported language: " + code) }
        return i
    }
}

/// `needle::Tokenizer` over the RAW SentencePiece dump at `.cact` position 805 (Cactus `export.py` format), plus
/// `mirage_piece` text rendering. Mirrors `ref_decoder.Tokenizer`.
public final class MirageTokenizer {
    public enum PieceType: UInt8 { case normal = 0, unknown = 1, control = 2, userDefined = 3, byte = 4 }

    public let pad: Int, eos: Int, bos: Int, unk: Int
    public let addDummyPrefix: Bool, byteFallback: Bool
    /// UTF-8 bytes of each piece as stored (U+2581 for spaces).
    public let pieces: [[UInt8]]
    public let scores: [Float]
    public let types: [UInt8]
    let rendered: [[UInt8]]
    let pieceID: [[UInt8]: Int]
    let markers: [[Unicode.Scalar]]
    let markerIDs: [Int]
    let byteID: [Int]

    /// Parses the RAW dump: header `<IIIIIBBH` (count, pad, eos, bos, unk, add_dummy_prefix, byte_fallback), then
    /// records `<fBH` (score, type, length) followed by the UTF-8 piece.
    public init(blob: Data) throws {
        let b = [UInt8](blob)
        guard b.count >= 24 else { throw MirageError("Tokenizer dump too short.") }
        func u32(_ at: Int) -> UInt32 {
            UInt32(b[at]) | UInt32(b[at + 1]) << 8 | UInt32(b[at + 2]) << 16 | UInt32(b[at + 3]) << 24
        }
        let n = Int(u32(0))
        pad = Int(u32(4)); eos = Int(u32(8)); bos = Int(u32(12)); unk = Int(u32(16))
        addDummyPrefix = b[20] != 0; byteFallback = b[21] != 0
        var off = 24
        var pieces: [[UInt8]] = [], scores: [Float] = [], types: [UInt8] = []
        pieces.reserveCapacity(n); scores.reserveCapacity(n); types.reserveCapacity(n)
        for i in 0..<n {
            guard off + 7 <= b.count else { throw MirageError("Tokenizer dump truncated at piece \(i).") }
            scores.append(Float(bitPattern: u32(off)))
            types.append(b[off + 4])
            let len = Int(b[off + 5]) | Int(b[off + 6]) << 8
            off += 7
            guard off + len <= b.count else { throw MirageError("Tokenizer dump truncated at piece \(i).") }
            let p = Array(b[off..<(off + len)])
            guard String(bytes: p, encoding: .utf8) != nil else { throw MirageError("Tokenizer piece \(i) is not UTF-8.") }
            pieces.append(p)
            off += len
        }
        self.pieces = pieces; self.scores = scores; self.types = types
        var ids: [[UInt8]: Int] = [:]
        for (i, p) in pieces.enumerated() { ids[p] = i } // later duplicates win, as a Python dict comprehension
        pieceID = ids
        let space: [UInt8] = [0xe2, 0x96, 0x81]
        rendered = (0..<n).map { i in
            let p = pieces[i]
            switch types[i] {
            case 4: return [MirageTokenizer.byteValue(p) ?? 0]
            case 1, 2: return []
            default: return MirageTokenizer.replace(p, space, [0x20])
            }
        }
        var bytes = [Int](repeating: -1, count: 256)
        for i in 0..<n where types[i] == 4 { if let v = MirageTokenizer.byteValue(pieces[i]) { bytes[Int(v)] = i } }
        byteID = bytes
        let user = (0..<n).filter { types[$0] == 3 }
        let scalars = user.map { Array(String(decoding: pieces[$0], as: UTF8.self).unicodeScalars) }
        let order = user.indices.sorted { scalars[$0].count > scalars[$1].count || (scalars[$0].count == scalars[$1].count && $0 < $1) }
        markers = order.map { scalars[$0] }
        markerIDs = order.map { user[$0] }
    }

    /// `<0xAB>` -> 0xAB.
    static func byteValue(_ p: [UInt8]) -> UInt8? {
        guard p.count >= 5 else { return nil }
        return UInt8(String(decoding: p[3..<5], as: UTF8.self), radix: 16)
    }

    static func replace(_ s: [UInt8], _ a: [UInt8], _ b: [UInt8]) -> [UInt8] {
        var out: [UInt8] = []
        out.reserveCapacity(s.count)
        var i = 0
        while i < s.count {
            if MirageBytes.startsWith(s, a, i) { out += b; i += a.count } else { out.append(s[i]); i += 1 }
        }
        return out
    }

    public var count: Int { pieces.count }

    /// `Tokenizer::token_text` (0x4c71c): BYTE -> the byte, UNKNOWN/CONTROL -> empty, else the piece with U+2581 -> space.
    public func pieceBytes(_ id: Int) -> [UInt8] {
        guard id >= 0, id < rendered.count else { return [] }
        return rendered[id]
    }

    /// `mirage_piece` (0xaff10): reference ids render as their decimal index, prefixed with `,` when the previous piece
    /// was a reference of the same kind (kind 1 detection, 2 region, 0 anything else). Returns (bytes, new kind).
    public func piece(_ id: Int, kind: Int) -> (bytes: [UInt8], kind: Int) {
        let k: Int, v: Int
        if id >= MirageVocab.detectionBase && id < MirageVocab.regionBase {
            k = 1; v = id - MirageVocab.detectionBase
        } else if id >= MirageVocab.regionBase && id < MirageVocab.size {
            k = 2; v = id - MirageVocab.regionBase
        } else {
            return (pieceBytes(id), 0)
        }
        return ((kind == k ? [0x2c] : []) + Array(String(v).utf8), k)
    }

    /// Concatenated `mirage_piece` bytes: the raw text `mirage_describe_json` parses.
    public func decode(_ ids: [Int]) -> [UInt8] {
        var out: [UInt8] = [], kind = 0
        for id in ids {
            let p = piece(id, kind: kind)
            out += p.bytes
            kind = p.kind
        }
        return out
    }

    /// `needle::Tokenizer::encode` as SentencePiece BPE by piece score (cactus `export.py` RefTokenizer): spaces -> U+2581,
    /// user-defined pieces matched longest first, byte fallback for unknown symbols.
    public func encode(_ text: String) -> [Int] {
        if text.isEmpty { return [] }
        var esc: [Unicode.Scalar] = []
        if addDummyPrefix { esc.append("\u{2581}") }
        for u in text.unicodeScalars { esc.append(u == " " ? "\u{2581}" : u) }
        var ids: [Int] = [], buf: [Unicode.Scalar] = []
        var i = 0
        outer: while i < esc.count {
            for (m, mid) in zip(markers, markerIDs) where !m.isEmpty && i + m.count <= esc.count {
                if Array(esc[i..<(i + m.count)]) == m {
                    ids += bpe(buf)
                    buf = []
                    ids.append(mid)
                    i += m.count
                    continue outer
                }
            }
            buf.append(esc[i])
            i += 1
        }
        return ids + bpe(buf)
    }

    func bpe(_ seg: [Unicode.Scalar]) -> [Int] {
        var syms: [[UInt8]] = seg.map { Array(String($0).utf8) }
        while syms.count > 1 {
            var best: Float = 0, bj = -1
            for j in 0..<(syms.count - 1) {
                if let k = pieceID[syms[j] + syms[j + 1]], bj < 0 || scores[k] > best { best = scores[k]; bj = j }
            }
            if bj < 0 { break }
            syms[bj] += syms[bj + 1]
            syms.remove(at: bj + 1)
        }
        var ids: [Int] = []
        for x in syms {
            if let k = pieceID[x] {
                ids.append(k)
            } else if byteFallback {
                ids += x.map { byteID[Int($0)] }
            } else {
                ids.append(unk)
            }
        }
        return ids
    }
}

/// `WhistleKeywords` (whistle_keywords @0xfec8): an Aho-Corasick trie over token ids used to bias keyword tokens.
/// Node: children sorted by id, failure link, depth, terminal flag, start flag (only on first-level nodes).
public struct MirageKeywordTrie: Equatable {
    public var children: [[(token: Int, child: Int)]] = [[]]
    public var link: [Int] = [0]
    public var depth: [Int] = [0]
    public var terminal: [Bool] = [false]
    public var start: [Bool] = [false]

    public init() {}

    public static func == (a: MirageKeywordTrie, b: MirageKeywordTrie) -> Bool {
        a.link == b.link && a.depth == b.depth && a.terminal == b.terminal && a.start == b.start
            && a.children.count == b.children.count
            && zip(a.children, b.children).allSatisfy { x, y in x.count == y.count && zip(x, y).allSatisfy { $0 == $1 } }
    }

    public var nodeCount: Int { children.count }

    /// `whistle_keywords(tokenizer, keywords)`: lines split on `\n`, trimmed of space/tab/CR, empty lines skipped;
    /// variants original / lower / title (ASCII `tolower`/`toupper` per byte, as the engine), deduplicated; each encoded
    /// as `" " + v` (start 0) and `v` (start 1); a variant with a non-normal, non-byte piece is dropped; breadth-first
    /// failure links.
    public init(tokenizer tk: MirageTokenizer, keywords: String) {
        self.init()
        if keywords.isEmpty { return }
        let all = Array(keywords.utf8)
        var lines: [[UInt8]] = []
        var cur: [UInt8] = []
        for c in all { if c == 0x0a { lines.append(cur); cur = [] } else { cur.append(c) } }
        lines.append(cur)
        func ws(_ c: UInt8) -> Bool { c == 0x20 || c == 0x09 || c == 0x0d }
        for raw in lines {
            var i = 0, j = raw.count
            while i < j, ws(raw[i]) { i += 1 }
            while j > i, ws(raw[j - 1]) { j -= 1 }
            let v = Array(raw[i..<j])
            if v.isEmpty { continue }
            func lower(_ c: UInt8) -> UInt8 { c >= 0x41 && c <= 0x5a ? c + 32 : c }
            func upper(_ c: UInt8) -> UInt8 { c >= 0x61 && c <= 0x7a ? c - 32 : c }
            let lo = v.map(lower)
            var title = lo
            for k in 0..<v.count where k == 0 || v[k - 1] == 0x20 { title[k] = upper(v[k]) }
            var variants: [[UInt8]] = []
            for x in [v, lo, title] where !variants.contains(x) { variants.append(x) }
            for x in variants {
                for st in [false, true] {
                    let ids = tk.encode(String(decoding: st ? x : [0x20] + x, as: UTF8.self))
                    if ids.isEmpty || ids.contains(where: { $0 >= 0 && (tk.types[$0] != 0 && tk.types[$0] != 4) }) { continue }
                    var node = 0
                    for tok in ids {
                        if let c = child(node, tok) {
                            node = c
                        } else {
                            let new = children.count
                            children.append([]); link.append(0); depth.append(depth[node] + 1)
                            terminal.append(false); start.append(node == 0 ? st : false)
                            let pos = children[node].firstIndex { $0.token > tok } ?? children[node].count
                            children[node].insert((tok, new), at: pos)
                            node = new
                        }
                    }
                    terminal[node] = true
                }
            }
        }
        var queue = children[0].map(\.child)
        var head = 0
        while head < queue.count {
            let u = queue[head]
            head += 1
            for (tok, v) in children[u] {
                var f = link[u]
                while f != 0 && child(f, tok) == nil { f = link[f] }
                let w = child(f, tok) ?? 0
                link[v] = w != v ? w : 0
                queue.append(v)
            }
        }
    }

    /// A trie from an engine dump (nodes with children pairs, link, depth, terminal, start).
    public init(children: [[(token: Int, child: Int)]], link: [Int], depth: [Int], terminal: [Bool], start: [Bool]) {
        self.children = children.map { $0.sorted { $0.token < $1.token } }
        self.link = link; self.depth = depth; self.terminal = terminal; self.start = start
    }

    public func child(_ node: Int, _ token: Int) -> Int? {
        let c = children[node]
        var lo = 0, hi = c.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if c[mid].token < token { lo = mid + 1 } else { hi = mid }
        }
        return lo < c.count && c[lo].token == token ? c[lo].child : nil
    }

    /// The keyword bias of `mirage_generate` (0xf7a8..0xf91c): from `node` along its failure links to the root, each
    /// child token not yet seen gets `logits[id] += weight * depth(child)` (fused) unless it is a start-only child and
    /// the previous piece did not end at a boundary. Returns token -> next trie node.
    public func bias(_ logits: inout [Float], node: Int, boundary: Bool, weight: Float) -> [Int: Int] {
        var cand: [Int: Int] = [:]
        var n = node
        while true {
            for (tok, c) in children[n] {
                if !boundary && start[c] { continue }
                if cand[tok] != nil { continue }
                var next = c
                if terminal[c] && c != 0 {
                    var x = c
                    while children[x].isEmpty {
                        x = link[x]
                        if x == 0 { next = 0; break }
                    }
                }
                cand[tok] = next
                logits[tok] = logits[tok].addingProduct(weight, Float(depth[c]))
            }
            if n == 0 { break }
            n = link[n]
        }
        return cand
    }
}
