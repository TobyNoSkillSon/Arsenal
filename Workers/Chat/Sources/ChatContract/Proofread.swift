// SPDX-License-Identifier: MIT
import Foundation

/// `proofread`: a language-only naturalness review built on the ordinary greedy chat path.
/// The prompt, chunking and tolerant reply parsing are pure so they are tested without inference.
public enum Proofread {
    public struct Flag: Codable, Sendable, Equatable {
        public let quote: String
        public let problem: String
        public let rewrite: String
        public let verbatim: Bool
    }
    public struct Chunk: Sendable, Equatable {
        public let flags: [Flag]
        public let naturalness: Double?
        public let verdict: String
        public let salvaged: Bool
    }
    public struct Request: Sendable {
        public let text: String
        public let language: String
        public let maxFlags: Int
        public init(_ params: [String: Any]) throws {
            guard let text = params["text"] as? String, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ChatFailure("proofread requires a nonempty text.")
            }
            guard text.count <= 60000 else { throw ChatFailure("text must be at most 60000 characters.") }
            let language = (params["language"] as? String ?? "pl").lowercased()
            guard Proofread.prompts[language] != nil else {
                throw ChatFailure("unsupported", "proofread supports these languages: \(Proofread.prompts.keys.sorted().joined(separator: ", ")).")
            }
            let maxFlags = try ChatRequest.integer(params, "max_flags", default: 12, range: 1...40)
            self.text = text; self.language = language; self.maxFlags = maxFlags
        }
    }

    /// Characters per judged chunk; split at line breaks so a sentence is never cut.
    public static let chunkCharacters = 2500
    public static let maxTokensPerChunk = 2048

    /// One prompt per supported language. Polish was calibrated on 8 Nov 2026 against two other judges.
    static let prompts: [String: String] = ["pl": polish]

    public static func prompt(language: String, maxFlags: Int, text: String) -> String {
        (prompts[language] ?? polish).replacingOccurrences(of: "{MAX_FLAGS}", with: String(maxFlags)) + text
    }

    /// Lines with CR/CRLF folded to LF and blank lines dropped. Spacing inside a line is left as written: a space
    /// before punctuation is itself something to flag. (HTML extraction artefacts are the caller's to clean.)
    public static func normalized(_ text: String) -> String {
        text.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
            .split(separator: "\n", omittingEmptySubsequences: false).map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }.joined(separator: "\n")
    }

    /// Splits at line breaks; a single line longer than the limit is split at sentence ends, then at spaces.
    public static func chunks(_ text: String, limit: Int = chunkCharacters) -> [String] {
        var pieces: [String] = []
        for line in normalized(text).split(separator: "\n").map(String.init) {
            if line.count <= limit { pieces.append(line); continue }
            var current = ""
            for sentence in sentences(line) {
                if !current.isEmpty && current.count + sentence.count > limit { pieces.append(current); current = "" }
                if sentence.count > limit {
                    for word in sentence.split(separator: " ") {
                        if !current.isEmpty && current.count + word.count + 1 > limit { pieces.append(current); current = "" }
                        current += (current.isEmpty ? "" : " ") + word
                    }
                } else {
                    current += (current.isEmpty ? "" : " ") + sentence
                }
            }
            if !current.isEmpty { pieces.append(current) }
        }
        var out: [String] = [], current = ""
        for piece in pieces {
            if !current.isEmpty && current.count + piece.count > limit { out.append(current); current = "" }
            current += piece + "\n"
        }
        if !current.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { out.append(current) }
        return out
    }

    static func sentences(_ line: String) -> [String] {
        var out: [String] = [], current = ""
        for ch in line {
            current.append(ch)
            if ".!?".contains(ch) { out.append(current.trimmingCharacters(in: .whitespaces)); current = "" }
        }
        if !current.trimmingCharacters(in: .whitespaces).isEmpty { out.append(current.trimmingCharacters(in: .whitespaces)) }
        return out.filter { !$0.isEmpty }
    }

    static func folded(_ s: String) -> String {
        s.replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression).trimmingCharacters(in: .whitespaces)
    }

    /// Parses one model reply against the chunk it judged. Malformed JSON keeps every complete flag object.
    public static func parse(reply: String, chunk: String, maxFlags: Int = 40) -> Chunk {
        guard let start = reply.firstIndex(of: "{") else { return Chunk(flags: [], naturalness: nil, verdict: "", salvaged: true) }
        // A stray "}" before the first "{" must not build a backwards range.
        let end = reply.lastIndex(of: "}").flatMap { $0 > start ? $0 : nil } ?? reply.index(before: reply.endIndex)
        let body = String(reply[start...end])
        var salvaged = false
        var object = decode(body) ?? decode(body.replacingOccurrences(of: ",\\s*([}\\]])", with: "$1", options: .regularExpression))
        if object == nil {
            salvaged = true
            var flags: [Any] = []
            let matches = flagPattern?.matches(in: body, range: NSRange(body.startIndex..., in: body)) ?? []
            for m in matches {
                if let r = Range(m.range, in: body), let f = decode(String(body[r])) { flags.append(f) }
            }
            var fields: [String: Any] = ["flags": flags]
            if let r = body.range(of: "\"naturalness\"\\s*:\\s*[0-9]+(\\.[0-9]+)?", options: .regularExpression),
                let n = Double(body[r].split(separator: ":").last!.trimmingCharacters(in: .whitespaces))
            {
                fields["naturalness"] = n
            }
            if let r = body.range(of: "\"verdict\"\\s*:\\s*\"[^\"]*\"", options: .regularExpression) {
                fields["verdict"] = body[r].split(separator: "\"", omittingEmptySubsequences: false).dropFirst(3).first.map(String.init)
            }
            object = fields
        }
        let fields = object ?? [:]
        let source = folded(chunk)
        var flags: [Flag] = []
        for case let f as [String: Any] in fields["flags"] as? [Any] ?? [] {
            let quote = (f["quote"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let rewrite = (f["rewrite"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            guard !quote.isEmpty, quote != rewrite else { continue } // an unchanged "rewrite" is not a flag
            if flags.count >= maxFlags { break }
            flags.append(Flag(quote: quote, problem: f["problem"] as? String ?? "", rewrite: rewrite, verbatim: source.contains(folded(quote))))
        }
        var naturalness = (fields["naturalness"] as? NSNumber)?.doubleValue
        if let n = naturalness, !(0...10).contains(n) { naturalness = nil }
        return Chunk(flags: flags, naturalness: naturalness, verdict: fields["verdict"] as? String ?? "", salvaged: salvaged)
    }

    static let flagPattern = try? NSRegularExpression(pattern: "\\{\\s*\"quote\"\\s*:.*?\\}", options: [.dotMatchesLineSeparators])

    static func decode(_ s: String) -> [String: Any]? {
        (try? JSONSerialization.jsonObject(with: Data(s.utf8))) as? [String: Any]
    }

    /// The operation's reply: every chunk's flags in order, the lowest score, the verdicts joined.
    public static func merge(_ parts: [Chunk], language: String, promptTokens: Int, completionTokens: Int) -> [String: Any] {
        let scores = parts.compactMap(\.naturalness)
        return [
            "flags": parts.flatMap(\.flags).map { ["quote": $0.quote, "problem": $0.problem, "rewrite": $0.rewrite, "verbatim": $0.verbatim] },
            "naturalness": scores.min().map { $0 as Any } ?? NSNull(),
            "verdict": parts.map(\.verdict).filter { !$0.isEmpty }.joined(separator: " "),
            "language": language, "chunks": parts.count, "salvaged": parts.contains(where: \.salvaged),
            "usage": ["prompt_tokens": promptTokens, "completion_tokens": completionTokens]
        ]
    }

    static let polish = """
        Jesteś polskim redaktorem językowym. Polski jest Twoim językiem ojczystym. Oceniasz WYŁĄCZNIE język tekstu: czy brzmi naturalnie, jakby od razu napisał go po polsku Polak, który dobrze pisze. Nie oceniasz treści, faktów, długości zdań, stylu ani tego, czy tekst jest przekonujący. Uwagi typu „zbyt formalne”, „zbyt suche”, „zbyt długie”, „mało informacyjne”, „zbyt entuzjastyczne” to NIE są błędy językowe: nie zgłaszaj ich.

        Przeczytaj cały tekst zdanie po zdaniu, łącznie z nagłówkami i krótkimi hasłami. Zgłoś tylko frazy, które naprawdę brzmią nie po polsku:
        - kalka z angielskiego (angielska budowa zdania przełożona słowo w słowo),
        - zła kolokacja (słowa, których Polak tak nie łączy),
        - dziwny szyk wyrazów,
        - telegraficzny ciąg rzeczowników,
        - imiesłów lub zaimek odnoszący się do złego słowa,
        - błąd gramatyczny, fleksyjny lub interpunkcyjny.

        Zasady:
        - Cytuj najkrótszy fragment, który zawiera problem (zwykle 2–8 słów), dokładnie tak, jak jest w tekście. Nie cytuj całych zdań.
        - Poprawka to naturalna polska wersja tego samego fragmentu: te same fakty, podobna długość. Poprawka musi różnić się od cytatu.
        - Nie zgłaszaj zamiany synonimu na synonim, jeśli oryginał jest równie naturalny. Tekst napisany poprawną polszczyzną może mieć pustą listę.
        - Terminy, które polscy informatycy zostawiają po angielsku, są w porządku (prompt, agent AI, API, MCP, fine-tuning, open source, e-commerce, MLX, kernele).
        - Krótkie hasła w CV (np. lista umiejętności) są normalne; zgłaszaj je tylko, jeśli brzmią nienaturalnie.
        - Najwyżej {MAX_FLAGS} uwag, od najpoważniejszej.

        Odpowiedz wyłącznie JSON-em, bez tekstu dookoła, w tym kształcie:
        {"flags": [{"quote": "…", "problem": "…", "rewrite": "…"}], "naturalness": 7, "verdict": "…"}
        gdzie naturalness to liczba od 0 (tekst przetłumaczony maszynowo) do 10 (tekst w pełni naturalny), a verdict to jedno zdanie po polsku.

        === TEKST ===

        """
}
