// SPDX-License-Identifier: Apache-2.0
// Port of HairDeck's card and chain post-processing (hairdeck/models/tokenizer.py, cards/tokens.py, cards/codec.py,
// cards/mesh.py, infer/glb.py, spring/chaindit.py decode, models/colormodel.py lab_to_srgb). No model computation runs
// here; everything is float64 on the CPU as upstream (numpy).
import Foundation

/// Card token layout `[root (3), latent (zdim), root width direction (3), shape class, existence]` and its statistics
/// (`data/token_stats_head.json`, `ckpt/card_vae/latent_stats_head.json`).
public struct HairDeckTokenizer: Sendable, Equatable {
    public var rootMu: [Double], rootSd: [Double], latentMu: [Double], latentSd: [Double]
    public var zdim: Int { latentMu.count }
    public var dim: Int { 3 + zdim + 3 + 2 }
    public var nrmStart: Int { 3 + zdim }
    public var clsIndex: Int { 6 + zdim }
    public var existIndex: Int { 7 + zdim }

    public init(rootMu: [Double], rootSd: [Double], latentMu: [Double], latentSd: [Double]) {
        self.rootMu = rootMu; self.rootSd = rootSd; self.latentMu = latentMu; self.latentSd = latentSd
    }

    /// From the two statistics files' JSON.
    public init(tokenStats: Data, latentStats: Data) throws {
        func object(_ d: Data) throws -> [String: Any] {
            guard let o = try JSONSerialization.jsonObject(with: d) as? [String: Any] else { throw HairDeckError("statistics file is not an object") }
            return o
        }
        func numbers(_ o: [String: Any], _ k: String) throws -> [Double] {
            guard let a = o[k] as? [NSNumber] else { throw HairDeckError("statistics file lacks \(k)") }
            return a.map(\.doubleValue)
        }
        let t = try object(tokenStats), l = try object(latentStats)
        self.init(rootMu: try numbers(t, "root_mu"), rootSd: try numbers(t, "root_sd"), latentMu: try numbers(l, "mu"), latentSd: try numbers(l, "sd"))
        guard rootMu.count == 3, rootSd.count == 3, latentSd.count == latentMu.count, !latentMu.isEmpty else { throw HairDeckError("statistics have the wrong sizes") }
    }

    public func root(_ t: [Double]) -> [Double] { (0..<3).map { t[$0] * rootSd[$0] + rootMu[$0] } }
    public func latent(_ t: [Double]) -> [Double] { (0..<zdim).map { t[3 + $0] * latentSd[$0] + latentMu[$0] } }
    public func exists(_ t: [Double]) -> Bool { t[existIndex] > 0 }

    /// `clean_tokens`: empty slots zeroed with existence -1; existing ones get a unit root direction, a +-1 class (0 -> 1)
    /// and existence +1. Rows of `dim` values.
    public func clean(_ rows: [[Double]]) -> [[Double]] {
        rows.map { t in
            guard exists(t) else {
                var z = [Double](repeating: 0, count: dim); z[existIndex] = -1; return z
            }
            var y = t
            let n = (0..<3).map { t[nrmStart + $0] }
            let len = max(sqrt(n.reduce(0) { $0 + $1 * $1 }), 1e-6)
            for k in 0..<3 { y[nrmStart + k] = n[k] / len }
            let c = t[clsIndex]
            y[clsIndex] = c > 0 ? 1 : c < 0 ? -1 : 1
            y[existIndex] = 1
            return y
        }
    }

    /// `sign_token_normals` on cleaned rows: each existing root direction points away from the mean of the card roots.
    public func signNormals(_ rows: [[Double]]) -> [[Double]] {
        let ex = rows.indices.filter { exists(rows[$0]) }
        guard !ex.isEmpty else { return rows }
        let roots = ex.map { root(rows[$0]) }
        let mean = (0..<3).map { k in roots.reduce(0) { $0 + $1[k] } / Double(roots.count) }
        var out = rows
        for (i, r) in zip(ex, roots) {
            let dot = (0..<3).reduce(0.0) { $0 + Double(Float(rows[i][nrmStart + $1])) * (r[$1] - mean[$1]) }
            if dot < 0 { for k in 0..<3 { out[i][nrmStart + k] = -rows[i][nrmStart + k] } }
        }
        return out
    }
}

public struct HairDeckError: Error, CustomStringConvertible {
    public let description: String
    /// The worker failure code the adapter reports.
    public let code: String
    public init(_ d: String, code: String = "invalid_request") { description = d; self.code = code }

    /// Generated values that are NaN or infinite (an FP16 overflow, a broken weight file) end the request with this
    /// error before they reach the JSON or GLB writers.
    public static func requireFinite<C: Collection>(_ values: C, _ what: String) throws where C.Element == Double {
        guard values.allSatisfy(\.isFinite) else {
            throw HairDeckError("HairDeck produced non-finite \(what); no files were written for it.", code: "non_finite_output")
        }
    }
}

/// One card: control points `(n, 8)` = xyz, width, thickness, unit root width direction (the same on every row), and
/// its shape (0 square, 1 triangle).
public struct HairDeckCard: Sendable, Equatable {
    public var points: [[Double]]
    public var shape: Int
    public init(points: [[Double]], shape: Int) { self.points = points; self.shape = shape }
}

public enum HairDeckCards {
    /// VAE output statistics (`ckpt/card_vae/stats.json`).
    public struct Norm: Sendable, Equatable {
        public var mu: [Double], sd: [Double]
        public init(mu: [Double], sd: [Double]) { self.mu = mu; self.sd = sd }
        public init(json: Data) throws {
            guard let o = try JSONSerialization.jsonObject(with: json) as? [String: Any], let mu = o["mu"] as? [NSNumber], let sd = o["sd"] as? [NSNumber],
                mu.count == 5, sd.count == 5
            else { throw HairDeckError("card VAE stats.json is malformed") }
            self.init(mu: mu.map(\.doubleValue), sd: sd.map(\.doubleValue))
        }
    }

    /// `tokens_to_cards` for one hairstyle: per existing slot (in slot order) the decoded VAE features of its first n rows
    /// (standardised `(L * 5)` row-major values), de-standardised, moved to the root, widths and thicknesses clipped at
    /// 0, with the unit root direction appended.
    public static func assemble(tokens rows: [[Double]], tokenizer: HairDeckTokenizer, features: [[Float]], counts: [Int], norm: Norm) -> [HairDeckCard] {
        let slots = rows.indices.filter { tokenizer.exists(rows[$0]) }
        precondition(slots.count == features.count && slots.count == counts.count)
        return zip(slots, zip(features, counts)).map { slot, fc in
            let (feat, n) = fc
            let t = rows[slot], root = tokenizer.root(t)
            var nrm = (0..<3).map { Double(Float(t[tokenizer.nrmStart + $0])) }
            let len = sqrt(nrm.reduce(0) { $0 + $1 * $1 }) + 1e-12
            nrm = nrm.map { $0 / len }
            let pts = (0..<n).map { j -> [Double] in
                var r = (0..<5).map { Double(feat[j * 5 + $0]) * norm.sd[$0] + norm.mu[$0] }
                for k in 0..<3 { r[k] += root[k] }
                r[3] = max(r[3], 0); r[4] = max(r[4], 0)
                return r + nrm
            }
            return HairDeckCard(points: pts, shape: t[tokenizer.clsIndex] > 0 ? 1 : 0)
        }
    }

    // MARK: Mesh (glb.cards_vf, the vectorised card_mesh_vf)

    static func unit(_ v: [Double]) -> [Double] {
        let n = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) + 1e-12
        return [v[0] / n, v[1] / n, v[2] / n]
    }
    static func cross(_ a: [Double], _ b: [Double]) -> [Double] {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    }
    static func dot(_ a: [Double], _ b: [Double]) -> Double { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }

    /// Tangents: the 5-point stencil `(-1/12, 2/3, 0, -2/3, 1/12)` over the clamped window around each point (n >= 5),
    /// else the root-to-tip direction.
    public static func tangents(_ p: [[Double]]) -> [[Double]] {
        let n = p.count
        if n < 5 { return Array(repeating: unit((0..<3).map { p[n - 1][$0] - p[0][$0] }), count: n) }
        let s: [Double] = [-1.0 / 12, 2.0 / 3, 0, -2.0 / 3, 1.0 / 12]
        return (0..<n).map { i in
            let lo = min(max(i - 2, 0), n - 5)
            return unit((0..<3).map { k in (0..<5).reduce(0.0) { $0 + s[$1] * p[lo + $1][k] } })
        }
    }

    /// Ring triangles of a card with `n` rings (`_ring_faces`).
    public static func ringFaces(_ n: Int) -> [[Int]] {
        var f = [[0, 2, 1], [0, 3, 2]]
        for i in 1..<max(n, 1) {
            let l = 4 * i
            f += [
                [l, l - 4, l + 1], [l + 1, l - 3, l + 2], [l + 2, l - 2, l + 3], [l + 3, l - 1, l], [l - 3, l + 1, l - 4],
                [l - 4, l, l - 1], [l - 1, l + 3, l - 2], [l - 2, l + 2, l - 3], [l, l + 1, l + 2], [l, l + 2, l + 3]
            ]
        }
        return f
    }

    /// Vertices `(4n, 3)` of one card (n >= 3): the root direction transported along the tangents with Bishop frames,
    /// ring `[p + w/2 N, p + t/up B, p - w/2 N, p - t/down B]` (square 2, 2; triangle 3, 6).
    public static func vertices(_ card: HairDeckCard) -> [[Double]] {
        let pts = card.points, n = pts.count
        let p = pts.map { Array($0[0..<3]) }
        let t = tangents(p)
        var normals = [[Double]](repeating: [0, 0, 0], count: n)
        let v0 = Array(pts[0][5..<8])
        normals[0] = unit((0..<3).map { v0[$0] - dot(v0, t[0]) * t[0][$0] })
        for i in 1..<n {
            let a = t[i - 1], b = t[i]
            let ax = cross(a, b), s = sqrt(dot(ax, ax)), c = min(max(dot(a, b), -1), 1)
            var m = normals[i - 1]
            if s > 1e-9 {
                let k = ax.map { $0 / s }, km = cross(k, m), kdm = dot(k, m)
                m = (0..<3).map { m[$0] * c + km[$0] * s + k[$0] * kdm * (1 - c) }
            }
            normals[i] = unit((0..<3).map { m[$0] - dot(m, b) * b[$0] })
        }
        let (up, down) = card.shape == 1 ? (3.0, 6.0) : (2.0, 2.0)
        var out: [[Double]] = []
        out.reserveCapacity(4 * n)
        for i in 0..<n {
            let nn = unit(normals[i])
            let tg = unit((0..<3).map { t[i][$0] - dot(t[i], nn) * nn[$0] })
            let b2 = cross(nn, tg)
            let w = pts[i][3], th = pts[i][4]
            out.append((0..<3).map { p[i][$0] + w / 2 * nn[$0] })
            out.append((0..<3).map { p[i][$0] + th / up * b2[$0] })
            out.append((0..<3).map { p[i][$0] - w / 2 * nn[$0] })
            out.append((0..<3).map { p[i][$0] - th / down * b2[$0] })
        }
        return out
    }

    /// `card_uv`: u across the width (0, 0.5, 1, 0.5 around a ring), v the arc length of the control points over the
    /// card length.
    public static func uv(_ card: HairDeckCard) -> [[Double]] {
        let v = arcFraction(card)
        return v.flatMap { vv in [[0.0, vv], [0.5, vv], [1.0, vv], [0.5, vv]] }
    }

    static func arcFraction(_ card: HairDeckCard) -> [Double] {
        let p = card.points
        var s = [0.0]
        for i in 1..<p.count { s.append(s[i - 1] + sqrt((0..<3).reduce(0.0) { $0 + pow(p[i][$1] - p[i - 1][$1], 2) })) }
        guard let total = s.last, total > 0 else { return (0..<p.count).map { Double($0) / Double(max(1, p.count - 1)) } }
        return s.map { $0 / total }
    }

    /// `card_vertex_colors`: per vertex the card's B colours (centres at (k + 0.5) / B of v), linear in between,
    /// constant beyond the end centres.
    public static func vertexColors(_ card: HairDeckCard, colors: [[Double]]) -> [[Double]] {
        let b = colors.count
        return uv(card).map { row in
            let x = row[1] * Double(b) - 0.5
            if x <= 0 { return colors[0] }
            if x >= Double(b - 1) { return colors[b - 1] }
            let i = Int(x.rounded(.down)), f = x - Double(i)
            return (0..<colors[0].count).map { colors[i][$0] * (1 - f) + colors[i + 1][$0] * f }
        }
    }

    // MARK: Colour

    /// `skimage.color.lab2rgb` (D65, 2 degree observer): Lab -> XYZ -> linear sRGB -> gamma, clipped to 0...1.
    public static func labToSRGB(_ lab: [Double]) -> [Double] {
        let fy = (lab[0] + 16) / 116, fx = fy + lab[1] / 500, fz = max(fy - lab[2] / 200, 0)
        func finv(_ t: Double) -> Double { t > 0.2068966 ? t * t * t : (t - 16.0 / 116) / 7.787 }
        let x = finv(fx) * 0.95047, y = finv(fy), z = finv(fz) * 1.08883
        let lin = [
            3.2404813432005266 * x - 1.5371515162713185 * y - 0.4985363261688878 * z,
            -0.9692549499965682 * x + 1.8759900014898907 * y + 0.0415559265582928 * z,
            0.0556466391351772 * x - 0.2040413383665112 * y + 1.0573110696453443 * z
        ]
        return lin.map { c in
            let g = c > 0.0031308 ? 1.055 * pow(c, 1 / 2.4) - 0.055 : 12.92 * c
            return min(max(g, 0), 1)
        }
    }

    public static func srgbToLinear(_ c: Double) -> Double { c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4) }

    /// `hair_color`: the median colour of the darker half of the hair pixels (sRGB 0...1), or a brown without hair.
    public static func hairColor(rgb: [UInt8], hair: [Bool]) -> [Double] {
        var px: [[Double]] = []
        for i in hair.indices where hair[i] { px.append([Double(rgb[3 * i]), Double(rgb[3 * i + 1]), Double(rgb[3 * i + 2])]) }
        guard !px.isEmpty else { return [0.4, 0.3, 0.25] }
        func median(_ a: [Double]) -> Double {
            let s = a.sorted(), n = s.count
            return n % 2 == 1 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2
        }
        let lum = px.map { 0.299 * $0[0] + 0.587 * $0[1] + 0.114 * $0[2] }
        let m = median(lum)
        let dark = zip(px, lum).filter { $0.1 <= m }.map(\.0)
        return (0..<3).map { k in median(dark.map { $0[k] }) / 255 }
    }

    // MARK: Chains (spring/chaindit.py decode)

    public struct Chain: Sendable, Equatable {
        public var path: [[Double]], joints: [[Double]], stiffness: Double
    }

    /// Chain tokens (rows of 27: 8 x 3 path, joint count, stiffness, existence) and the stats (26 mu, sd) -> chains.
    public static func decodeChains(_ rows: [[Double]], mu: [Double], sd: [Double], samples m: Int = 8) -> [Chain] {
        rows.compactMap { t in
            guard let last = t.last, last > 0 else { return nil }
            let v = (0..<(t.count - 1)).map { t[$0] * sd[$0] + mu[$0] }
            let path = (0..<m).map { Array(v[(3 * $0)..<(3 * $0 + 3)]) }
            let nj = Int(min(max(v[3 * m].rounded(.toNearestOrEven), 2), 20))
            var d = [0.0]
            for i in 1..<m { d.append(d[i - 1] + sqrt((0..<3).reduce(0.0) { $0 + pow(path[i][$1] - path[i - 1][$1], 2) })) }
            let joints = (0..<nj).map { j -> [Double] in
                let target = nj == 1 ? 0 : d[m - 1] * Double(j) / Double(nj - 1)
                return (0..<3).map { k in interp(target, d, path.map { $0[k] }) }
            }
            return Chain(path: path, joints: joints, stiffness: min(max(v[3 * m + 1], 0), 1))
        }
    }

    /// `np.interp` (xp increasing; ends held).
    static func interp(_ x: Double, _ xp: [Double], _ fp: [Double]) -> Double {
        if x <= xp[0] { return fp[0] }
        if x >= xp[xp.count - 1] { return fp[fp.count - 1] }
        var i = 0
        while i + 1 < xp.count && xp[i + 1] < x { i += 1 }
        let span = xp[i + 1] - xp[i]
        return span > 0 ? fp[i] + (fp[i + 1] - fp[i]) * (x - xp[i]) / span : fp[i + 1]
    }
}
