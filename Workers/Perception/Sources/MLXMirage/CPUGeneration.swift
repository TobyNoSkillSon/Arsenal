// SPDX-License-Identifier: MIT
import Foundation

/// `whistle::MirageLoopGuard` (feed @0xb7548, key @0xb7ec8): stops generation at a repeated line or at the first line
/// of a section beyond the last requested one. Mirrors `ref_decoder.MirageLoopGuard`.
public struct MirageLoopGuard {
    public enum Verdict: Int { case go = 0, repeated = 1, beyondSections = 2 }

    var buffer: [UInt8] = []
    var seen = Set<[UInt8]>()
    var thinkDone = false
    public let mode: Int

    public init(mode: Int = 5) { self.mode = mode }

    /// `'E<digits> rest'` -> `'E rest'`; any other line is its own key.
    static func key(_ line: [UInt8]) -> [UInt8] {
        if line.first == 0x45, line.count >= 2 {
            var j = 1
            while j < line.count, line[j] >= 0x30, line[j] <= 0x39 { j += 1 }
            if j >= 2, j < line.count, line[j] == 0x20 { return [0x45] + line[j...] }
        }
        return line
    }

    static func lineClass(_ line: [UInt8]) -> Int {
        guard let c = line.first else { return -1 }
        switch c {
        case 0x45: return MirageBytes.contains(line, [0x20, 0x2a]) ? 1 : 2
        case 0x52: return 4
        case 0x53: return 0
        case 0x54: return 3
        case 0x56: return 5
        default: return -1
        }
    }

    static func firstClass(_ c: UInt8) -> Int {
        switch c {
        case 0x53: return 0
        case 0x45: return 1
        case 0x54: return 3
        case 0x52: return 4
        case 0x56: return 5
        default: return -1
        }
    }

    /// `MirageLoopGuard::feed(piece)`.
    public mutating func feed(_ piece: [UInt8]) -> Verdict {
        if !thinkDone {
            buffer += piece
            let b = buffer
            let think = MirageBytes.think
            let ok: Bool
            if b.count >= 7 && MirageBytes.rfind(b, think) == 0 {
                ok = true
            } else {
                ok = b.count <= 7 && Array(think[0..<b.count]) == b
            }
            if !ok {
                thinkDone = true
                buffer = []
                return feed(b)
            }
            if b.count >= 8, let p = MirageBytes.find(b, MirageBytes.thinkEnd, 0) {
                thinkDone = true
                buffer = Array(b[(p + 8)...])
            }
            return .go
        }
        for c in piece {
            if c == 0x0a {
                let k = Self.key(buffer), cls = Self.lineClass(buffer)
                buffer = []
                if k.isEmpty { continue }
                if cls > mode { return .beyondSections }
                if seen.contains(k) { return .repeated }
                seen.insert(k)
            } else {
                buffer.append(c)
                if buffer.count == 1 && Self.firstClass(c) > mode { return .beyondSections }
            }
        }
        return .go
    }
}

/// Loop-guard mode of `mirage_generate` (0xf6b4..0xf70c): index of the last enabled section among scene, objects,
/// regions, text, relations, events; 0 if only scene; -1 if none.
public func mirageGuardMode(_ sections: [Bool]) -> Int {
    var m = sections[0] ? 0 : -1
    for i in 1..<6 where sections[i] { m = i }
    return m
}

/// The choice rule of `mirage_generate` (0xf920..0xf9e8): first maximum over text tokens [0, 8192), then detection refs
/// [8203, 8203+detections) and region refs [8267, 8267+regions) replace it only when strictly greater. Language tags
/// are never chosen.
public func mirageConstrainedArgmax(_ logits: [Float], detections: Int, regions: Int) -> Int {
    var best = 0
    for i in 1..<MirageVocab.text where logits[i] > logits[best] { best = i }
    for i in MirageVocab.detectionBase..<(MirageVocab.detectionBase + detections) where logits[i] > logits[best] { best = i }
    for i in MirageVocab.regionBase..<(MirageVocab.regionBase + regions) where logits[i] > logits[best] { best = i }
    return best
}

/// `(anonymous namespace)::mirage_generate` (@0xf568): greedy generation control. `step(token)` feeds one token to the
/// decoder and returns the next logits (8299 floats); it is called for the prompt [BOS = 2, 8192 + language] and then
/// once per kept token. Applies max_tokens (position limit `min(max_tokens + 2, positionLimit)`), the keyword bias, the
/// constrained choice, EOS, quote/boundary tracking and the loop guard. Returns the kept ids (no prompt, no EOS) and the
/// raw text (`mirage_piece` bytes) that `mirage_json` parses.
public func mirageGenerate(
    options: MirageOptions, language: Int, detections: Int, regions: Int,
    tokenizer: MirageTokenizer, trie: MirageKeywordTrie?, positionLimit: Int = 1536,
    step: (Int) throws -> [Float]
) throws -> (ids: [Int], text: [UInt8]) {
    precondition(detections >= 0 && detections <= MirageVocab.detections && regions >= 0 && regions <= MirageVocab.regions)
    let limit = options.maxTokens <= 0 ? positionLimit : (options.maxTokens >= positionLimit ? positionLimit : min(options.maxTokens + 2, positionLimit))
    var out: [Int] = []
    if limit <= 2 { return ([], []) }
    var logits: [Float] = []
    for tok in [MirageVocab.bos, MirageVocab.text + language] { logits = try step(tok) }
    var guardian = MirageLoopGuard(mode: mirageGuardMode(options.sections))
    var node = 0, boundary = true, inQuote = false, kind = 0, lastNewline = 0
    var pos = 2
    let separators: [UInt8] = Array("\n\r ={[(@>".utf8)
    while true {
        guard logits.count >= MirageVocab.size else { throw MirageError("Decoder step returned \(logits.count) logits, need \(MirageVocab.size).") }
        var lg = logits
        let cand = trie?.bias(&lg, node: node, boundary: boundary, weight: options.keywordBias) ?? [:]
        let tok = mirageConstrainedArgmax(lg, detections: detections, regions: regions)
        node = cand[tok] ?? 0
        if tok == MirageVocab.eos { break }
        out.append(tok)
        let p = tokenizer.piece(tok, kind: kind)
        kind = p.kind
        let piece = p.bytes
        if let last = piece.last {
            var q = inQuote
            for c in piece {
                if c == 0x22 { q.toggle() }
                if c == 0x0a { q = false }
            }
            inQuote = q
            boundary = last == 0x22 ? q : separators.contains(last)
        }
        let verdict = guardian.feed(piece)
        if verdict == .repeated { out.removeSubrange(lastNewline...); break }
        if verdict == .beyondSections { break }
        if piece.contains(0x0a) { lastNewline = out.count }
        pos += 1
        if pos == limit { break } // the reference steps once more first; those logits are never read
        logits = try step(tok)
    }
    return (out, tokenizer.decode(out))
}
