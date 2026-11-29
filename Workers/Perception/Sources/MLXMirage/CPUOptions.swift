// SPDX-License-Identifier: MIT
import Foundation

/// The engine's `whistle::MirageFilter`: every option `cactus_describe` accepts, with the engine's defaults.
/// Field order and meaning follow the engine struct (byte offsets in brackets; method in models/mirage/log/001-port.md).
public struct MirageOptions: Equatable {
    /// `whistle::kMirageSections`.
    public static let sectionNames = ["scene", "objects", "regions", "text", "relations", "events", "reasoning"]
    /// `whistle::kMirageFields`.
    public static let fieldNames = ["bbox", "score", "point", "position", "description", "count", "mask"]
    /// `whistle::kMirageMaskFormats`.
    public static let maskFormatNames = ["largest", "merged", "polygons", "bitmap"]

    /// [0x00..0x06] scene, objects, regions, text, relations, events, reasoning.
    public var sections: [Bool] = [true, true, true, true, true, true, true]
    /// [0x07..0x0d] bbox, score, point, position, description, count, mask (point off by default).
    public var fields: [Bool] = [true, true, false, true, true, true, true]
    /// [0x10] 0 largest, 1 merged, 2 polygons, 3 bitmap.
    public var maskFormat: Int = 0
    /// [0x14] object peak threshold (vision_peaks kind 0).
    public var conf: Float = 0.3
    /// [0x18] text-line peak threshold (vision_peaks kind 1).
    public var textConf: Float = 0.3
    /// [0x1c] 0 = engine cap (64).
    public var maxObjects: Int = 0
    /// [0x20] 0 = engine cap (32).
    public var maxTextLines: Int = 0
    /// [0x24] NMS IoU threshold.
    public var iou: Float = 0.7
    /// [0x28] keyword logit bias.
    public var keywordBias: Float = 2.0
    /// [0x2c] mask probability threshold.
    public var maskThreshold: Float = 0.5
    /// [0x30] Douglas-Peucker tolerance in mask cells.
    public var maskTolerance: Float = 0.15
    /// [0x34]
    public var nms: Bool = true
    /// [0x35]
    public var agnosticNMS: Bool = false
    /// [0x38] 0 = engine generation budget.
    public var maxTokens: Int = 0

    public init() {}

    /// Option parsing of `_cactus_describe` (0x7d70..0x8434): defaults, unknown keys ignored, the engine's error texts
    /// ("invalid options: ..."). Empty data gives the defaults. Mirrors `ref_output.parse_options`.
    public init(json: Data) throws {
        self.init()
        if json.isEmpty { return }
        let bytes = [UInt8](json)
        guard String(bytes: bytes, encoding: .utf8) != nil, let root = try? OptionJSON.parse(bytes),
            case .object(let pairs) = root
        else {
            throw MirageError("invalid options: options are not valid JSON")
        }
        var o: [String: OptionJSON] = [:]
        for (k, v) in pairs { o[k] = v } // duplicate keys: last one wins (Python json)

        func fail(_ message: String) -> MirageError { MirageError("invalid options: " + message) }

        func names(_ key: String, _ table: [String], _ current: [Bool]) throws -> [Bool] {
            guard let v = o[key] else { return current }
            guard case .array(let items) = v else { throw fail(key + " must be a list of names") }
            var strings: [String] = []
            for item in items {
                guard case .string(let s) = item else { throw fail(key + " must be a list of names") }
                strings.append(s)
            }
            var out = [Bool](repeating: false, count: table.count)
            for s in strings {
                guard let i = table.firstIndex(of: s) else { throw fail(key + " has an unknown name " + s) }
                out[i] = true
            }
            return out
        }

        func number(_ key: String, _ hi: Double, _ current: Float) throws -> Float {
            guard let v = o[key] else { return current }
            let message = key + " must be a number from 0.0 " + (hi < 3e38 ? String(format: "to %.1f", hi) : "up")
            switch v {
            case .integer(let digits):
                if let i = Int(digits) {
                    guard i >= 0, Double(i) <= hi else { throw fail(message) }
                    return Float(i)
                }
                // Beyond 64 bits: only a huge positive integer can still be in range (mask_tolerance).
                guard !digits.hasPrefix("-"), let d = Double(digits), d <= hi else { throw fail(message) }
                return Float(d)
            case .double(let d):
                guard d >= 0, d <= hi else { throw fail(message) }
                return Float(d)
            default:
                throw fail(message)
            }
        }

        func flag(_ key: String, _ current: Bool) throws -> Bool {
            guard let v = o[key] else { return current }
            guard case .bool(let b) = v else { throw fail(key + " must be true or false") }
            return b
        }

        func count(_ key: String, _ current: Int) throws -> Int {
            guard let v = o[key] else { return current }
            let message = key + " must be a whole number of at least 1"
            guard case .integer(let digits) = v else { throw fail(message) }
            if let i = Int(digits) {
                guard i >= 1 else { throw fail(message) }
                return i
            }
            guard !digits.hasPrefix("-") else { throw fail(message) }
            return Int.max // DECIDED: integers beyond 64 bits saturate
        }

        sections = try names("sections", Self.sectionNames, sections)
        fields = try names("fields", Self.fieldNames, fields)
        if let v = o["mask_format"] {
            guard case .string(let s) = v, let i = Self.maskFormatNames.firstIndex(of: s) else {
                throw fail("mask_format must be largest, merged, polygons or bitmap")
            }
            maskFormat = i
        }
        conf = try number("conf", 1.0, conf)
        textConf = try number("text_conf", 1.0, textConf)
        iou = try number("iou", 1.0, iou)
        nms = try flag("nms", nms)
        agnosticNMS = try flag("agnostic_nms", agnosticNMS)
        maxObjects = try count("max_objects", maxObjects)
        maxTextLines = try count("max_text_lines", maxTextLines)
        maxTokens = try count("max_tokens", maxTokens)
        keywordBias = try number("keyword_bias", 100.0, keywordBias)
        maskThreshold = try number("mask_threshold", 1.0, maskThreshold)
        maskTolerance = try number("mask_tolerance", 3.4028234663852886e38, maskTolerance)
    }

    /// Reads the engine's 0x60-byte `MirageFilter` struct as captured on `_cactus_describe`'s stack (`filter.bin`).
    public init(filterBytes b: [UInt8]) throws {
        guard b.count >= 0x3c else { throw MirageError("MirageFilter needs 60 bytes, got \(b.count).") }
        func u32(_ at: Int) -> UInt32 {
            UInt32(b[at]) | UInt32(b[at + 1]) << 8 | UInt32(b[at + 2]) << 16 | UInt32(b[at + 3]) << 24
        }
        func i32(_ at: Int) -> Int { Int(Int32(bitPattern: u32(at))) }
        func f32(_ at: Int) -> Float { Float(bitPattern: u32(at)) }
        sections = (0..<7).map { b[$0] != 0 }
        fields = (7..<14).map { b[$0] != 0 }
        maskFormat = i32(0x10)
        conf = f32(0x14); textConf = f32(0x18)
        maxObjects = i32(0x1c); maxTextLines = i32(0x20)
        iou = f32(0x24); keywordBias = f32(0x28); maskThreshold = f32(0x2c); maskTolerance = f32(0x30)
        nms = b[0x34] != 0; agnosticNMS = b[0x35] != 0
        maxTokens = i32(0x38)
    }

    /// `MirageFilter::sections[name]`.
    public func section(_ name: String) -> Bool { sections[Self.sectionNames.firstIndex(of: name)!] }
    /// `MirageFilter::fields[name]`.
    public func field(_ name: String) -> Bool { fields[Self.fieldNames.firstIndex(of: name)!] }
}

/// A strict JSON reader with Python `json.loads` semantics where they matter for options: integers and floats stay
/// apart, `NaN` / `Infinity` / `-Infinity` are accepted, control characters inside strings are rejected.
enum OptionJSON: Equatable {
    case object([(String, OptionJSON)])
    case array([OptionJSON])
    case string(String)
    case integer(String)
    case double(Double)
    case bool(Bool)
    case null

    static func == (a: OptionJSON, b: OptionJSON) -> Bool {
        switch (a, b) {
        case (.object(let x), .object(let y)): return x.count == y.count && zip(x, y).allSatisfy { $0.0 == $1.0 && $0.1 == $1.1 }
        case (.array(let x), .array(let y)): return x == y
        case (.string(let x), .string(let y)): return x == y
        case (.integer(let x), .integer(let y)): return x == y
        case (.double(let x), .double(let y)): return x == y || (x.isNaN && y.isNaN)
        case (.bool(let x), .bool(let y)): return x == y
        case (.null, .null): return true
        default: return false
        }
    }

    struct Bad: Error {}

    static func parse(_ s: [UInt8]) throws -> OptionJSON {
        var p = Parser(s: s)
        p.ws()
        let v = try p.value(depth: 0)
        p.ws()
        guard p.i == s.count else { throw Bad() }
        return v
    }

    private struct Parser {
        let s: [UInt8]
        var i = 0

        mutating func ws() {
            while i < s.count, s[i] == 0x20 || s[i] == 0x09 || s[i] == 0x0a || s[i] == 0x0d { i += 1 }
        }

        func starts(_ word: String) -> Bool {
            let w = Array(word.utf8)
            return i + w.count <= s.count && Array(s[i..<(i + w.count)]) == w
        }

        mutating func value(depth: Int) throws -> OptionJSON {
            guard i < s.count, depth < 512 else { throw Bad() }
            switch s[i] {
            case 0x7b:
                i += 1; ws()
                var pairs: [(String, OptionJSON)] = []
                if i < s.count, s[i] == 0x7d { i += 1; return .object(pairs) }
                while true {
                    ws()
                    guard i < s.count, s[i] == 0x22 else { throw Bad() }
                    let k = try string()
                    ws()
                    guard i < s.count, s[i] == 0x3a else { throw Bad() }
                    i += 1; ws()
                    pairs.append((k, try value(depth: depth + 1)))
                    ws()
                    guard i < s.count else { throw Bad() }
                    if s[i] == 0x2c { i += 1; continue }
                    if s[i] == 0x7d { i += 1; return .object(pairs) }
                    throw Bad()
                }
            case 0x5b:
                i += 1; ws()
                var items: [OptionJSON] = []
                if i < s.count, s[i] == 0x5d { i += 1; return .array(items) }
                while true {
                    ws()
                    items.append(try value(depth: depth + 1))
                    ws()
                    guard i < s.count else { throw Bad() }
                    if s[i] == 0x2c { i += 1; continue }
                    if s[i] == 0x5d { i += 1; return .array(items) }
                    throw Bad()
                }
            case 0x22:
                return .string(try string())
            default:
                if starts("true") { i += 4; return .bool(true) }
                if starts("false") { i += 5; return .bool(false) }
                if starts("null") { i += 4; return .null }
                if starts("NaN") { i += 3; return .double(.nan) }
                if starts("Infinity") { i += 8; return .double(.infinity) }
                if starts("-Infinity") { i += 9; return .double(-.infinity) }
                return try number()
            }
        }

        mutating func number() throws -> OptionJSON {
            let start = i
            func digit(_ j: Int) -> Bool { j < s.count && s[j] >= 0x30 && s[j] <= 0x39 }
            if i < s.count, s[i] == 0x2d { i += 1 }
            guard digit(i) else { throw Bad() }
            if s[i] == 0x30 { i += 1 } else { while digit(i) { i += 1 } }
            var isInt = true
            if i < s.count, s[i] == 0x2e, digit(i + 1) {
                isInt = false
                i += 1
                while digit(i) { i += 1 }
            }
            if i < s.count, s[i] | 0x20 == 0x65 {
                var j = i + 1
                if j < s.count, s[j] == 0x2b || s[j] == 0x2d { j += 1 }
                if digit(j) {
                    isInt = false
                    i = j
                    while digit(i) { i += 1 }
                }
            }
            let text = String(decoding: s[start..<i], as: UTF8.self)
            if isInt { return .integer(text) }
            guard let d = Double(text) else { throw Bad() }
            return .double(d)
        }

        mutating func hex4() throws -> UInt32 {
            guard i + 4 <= s.count else { throw Bad() }
            var v: UInt32 = 0
            for _ in 0..<4 {
                let c = s[i]
                let d: UInt32
                switch c {
                case 0x30...0x39: d = UInt32(c - 0x30)
                case 0x41...0x46: d = UInt32(c - 0x41 + 10)
                case 0x61...0x66: d = UInt32(c - 0x61 + 10)
                default: throw Bad()
                }
                v = v * 16 + d
                i += 1
            }
            return v
        }

        mutating func string() throws -> String {
            i += 1
            var scalars = String.UnicodeScalarView()
            var raw: [UInt8] = []
            func flush() {
                if !raw.isEmpty { scalars.append(contentsOf: String(decoding: raw, as: UTF8.self).unicodeScalars); raw = [] }
            }
            while true {
                guard i < s.count else { throw Bad() }
                let c = s[i]
                if c == 0x22 { i += 1; break }
                if c < 0x20 { throw Bad() }
                if c != 0x5c { raw.append(c); i += 1; continue }
                flush()
                i += 1
                guard i < s.count else { throw Bad() }
                let e = s[i]
                i += 1
                switch e {
                case 0x22: scalars.append("\"")
                case 0x5c: scalars.append("\\")
                case 0x2f: scalars.append("/")
                case 0x62: scalars.append("\u{08}")
                case 0x66: scalars.append("\u{0c}")
                case 0x6e: scalars.append("\n")
                case 0x72: scalars.append("\r")
                case 0x74: scalars.append("\t")
                case 0x75:
                    var u = try hex4()
                    if (0xd800..<0xdc00).contains(u), i + 6 <= s.count, s[i] == 0x5c, s[i + 1] == 0x75 {
                        let save = i
                        i += 2
                        let low = try hex4()
                        if (0xdc00..<0xe000).contains(low) { u = 0x10000 + ((u - 0xd800) << 10) + (low - 0xdc00) } else { i = save }
                    }
                    scalars.append(Unicode.Scalar(u) ?? "\u{fffd}") // lone surrogates cannot live in a Swift String
                default: throw Bad()
                }
            }
            flush()
            return String(scalars)
        }
    }
}
