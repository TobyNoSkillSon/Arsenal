// SPDX-License-Identifier: MIT
import Foundation

/// A text field longer than the model's schema allows, read from the validator's words
/// ("input.prompt: string too long (5000 characters, at most 4096)"), so a tool window can say which field is over and by
/// how much, under that field, instead of the bare "string too long" (Make Music once said only that; a user cut the
/// lyrics in half and it still failed, because the style prompt was the field over its limit).
struct LengthProblem: Equatable {
    var key: String
    var count: Int
    var limit: Int
    /// The limit counts UTF-8 bytes rather than characters.
    var bytes: Bool

    init(key: String, count: Int, limit: Int, bytes: Bool) { self.key = key; self.count = count; self.limit = limit; self.bytes = bytes }

    /// The first top-level field over its length limit in a validator message (several problems are joined with "; ").
    init?(_ raw: String) {
        let pattern = #"(?:^|; )input\.([A-Za-z0-9_]+): (UTF-8 )?string too long \((\d+) (?:characters|bytes), at most (\d+)\)"#
        guard let regex = try? NSRegularExpression(pattern: pattern),
            let match = regex.firstMatch(in: raw, range: NSRange(raw.startIndex..., in: raw)),
            let key = Range(match.range(at: 1), in: raw).map({ String(raw[$0]) }),
            let count = Range(match.range(at: 3), in: raw).flatMap({ Int(raw[$0]) }),
            let limit = Range(match.range(at: 4), in: raw).flatMap({ Int(raw[$0]) })
        else { return nil }
        self.key = key; self.count = count; self.limit = limit
        self.bytes = match.range(at: 2).location != NSNotFound
    }

    /// "Prompt: 5,000 characters, 904 over the limit of 4,096."
    func line(title: String) -> String {
        let unit = bytes ? "bytes" : "characters"
        return "\(title): \(Self.number(count)) \(unit), \(Self.number(count - limit)) over the limit of \(Self.number(limit))."
    }

    private static func number(_ n: Int) -> String {
        let f = NumberFormatter()
        f.numberStyle = .decimal; f.locale = Locale(identifier: "en_US_POSIX"); f.usesGroupingSeparator = true; f.groupingSeparator = ","; f.groupingSize = 3
        return f.string(from: NSNumber(value: n)) ?? String(n)
    }
}
