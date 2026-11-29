// SPDX-License-Identifier: MIT
import Foundation

/// A polygon vertex in mask-cell units (cell j spans [j, j+1]).
public struct MiragePoint: Equatable {
    public var x: Float, y: Float
    public init(x: Float, y: Float) { self.x = x; self.y = y }
}

/// The engine's mask writers: `lines_mask` (0xbfc44), `mirage_pieces`, `mirage_simplify`, the merged-ring builder and
/// `lines_polygon` (0xc3570). All float32 in the engine's op order (spec section 7).
public enum MirageMasks {
    /// `lines_mask`: `,"mask":` plus the mask of one box in the filter's format (largest / merged / polygons / bitmap).
    public static func linesMask(_ box: MirageBox, _ mask: [Float], _ g: MirageGrounding, _ f: MirageOptions) -> [UInt8] {
        var out = Array(",\"mask\":".utf8)
        if f.maskFormat == 3 { return out + bitmap(mask, box, g, threshold: f.maskThreshold) }
        let ps = pieces(mask, res: g.maskRes, threshold: f.maskThreshold, tolerance: f.maskTolerance)
        switch f.maskFormat {
        case 0: out += polygon(ps.first ?? [], g)
        case 1: out += polygon(merged(ps), g)
        default:
            out.append(0x5b)
            for (i, p) in ps.enumerated() {
                if i > 0 { out.append(0x2c) }
                out += polygon(p, g)
            }
            out.append(0x5d)
        }
        return out
    }

    /// `lines_mask` bitmap branch (`mask_format == 3`): COCO RLE `{"size":[H,W],"counts":[...]}` at image resolution,
    /// column-major, bilinear sample of the R*R mask inside the box window, fused as the engine fuses.
    public static func bitmap(_ m: [Float], _ box: MirageBox, _ g: MirageGrounding, threshold thr: Float) -> [UInt8] {
        let grid = g.maskRes, width = g.width, height = g.height
        let sx = g.sx, sy = g.sy
        let milli: Float = 0.001
        let heightF = Float(height), widthF = Float(width), gridF = Float(grid)
        let ys = heightF * milli, xs = widthF * milli
        let y1 = Float.minimum(sy * box.y0, 1000) * ys
        let y2 = Float.minimum(sy * box.y1, 1000) * ys
        let x1 = Float.minimum(sx * box.x0, 1000) * xs
        let x2 = Float.minimum(sx * box.x1, 1000) * xs
        let r0 = max(ceilInt(y1), 0)
        let r0c = min(r0, height)
        var r1 = ceilInt(y2)
        r1 = max(r1, r0c)
        r1 = min(r1, height)
        var counts: [Int] = []
        var run = 0, val = 0
        var rows: [(Int, Int, Float)] = []
        if r0c < r1 {
            for r in r0c..<r1 {
                var fy = ((Float(r) + 0.5) * gridF) / (sy * heightF)
                fy += -0.5
                let fl = fy.rounded(.down)
                let y0 = floorInt(fy)
                let wy = fy - fl
                rows.append((min(max(y0, 0), grid - 1), min(max(y0, -1) + 1, grid - 1), wy))
            }
        }
        let sxW = sx * widthF
        for c in 0..<max(width, 0) {
            let cf = Float(c)
            if !(x1 <= cf && x2 > cf) {
                if height >= 1 {
                    if val != 0 { counts.append(run); run = 0; val = 0 }
                    run += height
                }
                continue
            }
            if r0c >= 1 {
                if val != 0 { counts.append(run); run = 0; val = 0 }
                run += r0c
            }
            if r0 < r1 {
                var fx = ((cf + 0.5) * gridF) / sxW
                fx += -0.5
                let x0 = floorInt(fx)
                let wx = fx - fx.rounded(.down)
                let iwx: Float = 1.0 - wx
                let xc0 = min(max(x0, 0), grid - 1)
                let xc1 = min(max(x0, -1) + 1, grid - 1)
                for (yc0, yc1, wy) in rows {
                    let top = (m[yc0 * grid + xc0] * iwx).addingProduct(m[yc0 * grid + xc1], wx)
                    var d = (-top).addingProduct(m[yc1 * grid + xc0], iwx) // fnmsub: a*b - c, fused
                    d = d.addingProduct(m[yc1 * grid + xc1], wx)
                    let v = top.addingProduct(wy, d)
                    let bit = v >= thr ? 1 : 0
                    if bit == val {
                        run += 1
                    } else {
                        counts.append(run)
                        val = bit
                        run = 1
                    }
                }
            }
            if height - r1 >= 1 {
                if val != 0 { counts.append(run); run = 0; val = 0 }
                run += height - r1
            }
        }
        counts.append(run)
        return Array("{\"size\":[\(height),\(width)],\"counts\":[\(counts.map(String.init).joined(separator: ","))]}".utf8)
    }

    /// `mirage_pieces(mask, R, threshold, tolerance)`: marching squares on the zero-padded grid, contour tracing by
    /// edge keys, outer contours only (orientation of the largest), sorted by |area| descending, pieces whose first
    /// vertex lies inside an earlier piece dropped, Douglas-Peucker, clamped to [0, R].
    public static func pieces(_ mask: [Float], res grid: Int, threshold thr: Float, tolerance tol: Float) -> [[MiragePoint]] {
        let span = grid + 2
        var padded = [Float](repeating: 0, count: span * span)
        if grid > 0 {
            for i in 0..<grid { for j in 0..<grid { padded[(i + 1) * span + (j + 1)] = mask[i * grid + j] } }
        }
        let on = padded.map { $0 >= thr }
        let keys = 2 * span * span
        var adj = [[Int]](repeating: [], count: keys)
        var live = 0
        func seg(_ a: Int, _ b: Int) {
            if adj[a].isEmpty { live += 1 }
            adj[a].append(b)
        }
        if grid >= 0 {
            for y in 0...grid {
                for x in 0...grid {
                    let c =
                        (on[y * span + x] ? 8 : 0) | (on[y * span + x + 1] ? 4 : 0) | (on[(y + 1) * span + x + 1] ? 2 : 0)
                        | (on[(y + 1) * span + x] ? 1 : 0)
                    if c == 0 || c == 15 { continue }
                    let keyTop = 2 * (x + y * span), keyLeft = keyTop + 1
                    let keyRight = 2 * ((x + 1) + y * span) + 1, keyBottom = 2 * (x + (y + 1) * span)
                    var center: Float = 0
                    if c == 5 || c == 10 {
                        center = ((padded[y * span + x + 1] + padded[y * span + x]) + (padded[(y + 1) * span + x + 1] + padded[(y + 1) * span + x])) * 0.25
                    }
                    switch c {
                    case 1: seg(keyBottom, keyLeft)
                    case 2: seg(keyRight, keyBottom)
                    case 3: seg(keyRight, keyLeft)
                    case 4: seg(keyTop, keyRight)
                    case 5:
                        if center < thr { seg(keyTop, keyRight); seg(keyBottom, keyLeft) } else { seg(keyTop, keyLeft); seg(keyBottom, keyRight) }
                    case 6: seg(keyTop, keyBottom)
                    case 7: seg(keyTop, keyLeft)
                    case 8: seg(keyLeft, keyTop)
                    case 9: seg(keyBottom, keyTop)
                    case 10:
                        if center < thr { seg(keyLeft, keyTop); seg(keyRight, keyBottom) } else { seg(keyLeft, keyBottom); seg(keyRight, keyTop) }
                    case 11: seg(keyRight, keyTop)
                    case 12: seg(keyLeft, keyRight)
                    case 13: seg(keyBottom, keyRight)
                    default: seg(keyLeft, keyBottom) // 14
                    }
                }
            }
        }

        func point(_ k: Int) -> MiragePoint {
            let p = k >> 1
            let y = p / span, x = p % span
            let a = padded[y * span + x]
            if k & 1 == 0 {
                let b = padded[y * span + x + 1]
                let t: Float = a == b ? 0.5 : (thr - a) / (b - a)
                return MiragePoint(x: (t + Float(x)) + -0.5, y: Float(y) + -0.5)
            }
            let b = padded[(y + 1) * span + x]
            let t: Float = a == b ? 0.5 : (thr - a) / (b - a)
            return MiragePoint(x: Float(x) + -0.5, y: (t + Float(y)) + -0.5)
        }

        var contours: [[MiragePoint]] = []
        var lowest = 0 // keys are only removed while tracing, so the smallest live key never decreases
        while live > 0 {
            while adj[lowest].isEmpty { lowest += 1 }
            let start = lowest
            var pts: [MiragePoint] = []
            var cur = start
            while !adj[cur].isEmpty {
                let next = adj[cur].removeLast()
                if adj[cur].isEmpty { live -= 1 }
                pts.append(point(cur))
                if next == start { break }
                cur = next
            }
            contours.append(pts)
        }

        let areas = contours.map(area2)
        var best: Float = 0
        for (i, c) in contours.enumerated() where !c.isEmpty && abs(areas[i]) > abs(best) { best = areas[i] }
        var outer: [(pts: [MiragePoint], area: Float)] = []
        for (i, c) in contours.enumerated() where areas[i] * best > 0 { outer.append((c, abs(areas[i]))) }
        let order = outer.indices.sorted { a, b in
            outer[a].area > outer[b].area || (!(outer[b].area > outer[a].area) && a < b)
        }
        let sorted = order.map { outer[$0].pts }
        var res: [[MiragePoint]] = []
        let gridF = Float(grid)
        for (i, c) in sorted.enumerated() {
            if i > 0, (0..<i).contains(where: { inside(c[0], sorted[$0]) }) { continue }
            if c.count <= 2 { continue }
            let simp = simplify(c, tolerance: tol).map {
                MiragePoint(x: Float.minimum(Float.maximum($0.x, 0), gridF), y: Float.minimum(Float.maximum($0.y, 0), gridF))
            }
            if !simp.isEmpty { res.append(simp) }
        }
        return res
    }

    /// Signed shoelace sum as the NEON code computes it: two interleaved fused lanes, then an unfused scalar tail.
    static func area2(_ pts: [MiragePoint]) -> Float {
        let n = pts.count
        if n == 0 { return 0 }
        var lanes: [Float] = [0, 0]
        let m = n >= 2 ? n & ~1 : 0
        for i in 0..<m {
            let j = (i + 1) % n
            var acc = lanes[i & 1].addingProduct(pts[j].y, pts[i].x)
            acc = acc.addingProduct(-pts[j].x, pts[i].y)
            lanes[i & 1] = acc
        }
        var s: Float = m > 0 ? lanes[0] + lanes[1] : 0
        if m < n {
            for i in m..<n {
                let j = (i + 1) % n
                s = (pts[i].x * pts[j].y) + s
                s -= pts[i].y * pts[j].x
            }
        }
        return s
    }

    /// Even-odd ray cast used to drop pieces nested in an earlier piece.
    static func inside(_ p: MiragePoint, _ poly: [MiragePoint]) -> Bool {
        guard var prev = poly.last else { return false }
        var result = false
        for cur in poly {
            if (cur.y > p.y) == (prev.y <= p.y) {
                let xi = ((prev.x - cur.x) * (p.y - cur.y)) / (prev.y - cur.y) + cur.x
                if p.x < xi { result.toggle() }
            }
            prev = cur
        }
        return result
    }

    /// `mirage_simplify(pts, tol)` (lambda 0xc67a0): Douglas-Peucker on the closed ring split at 0 and n/2.
    public static func simplify(_ pts: [MiragePoint], tolerance tol: Float) -> [MiragePoint] {
        let n = pts.count
        if n == 0 { return [] }
        var keep = [Bool](repeating: false, count: n)
        func dp(_ lo: Int, _ hi: Int) {
            let a = pts[lo], b = pts[hi % n]
            let dx = b.x - a.x, dy = b.y - a.y
            let length = hypotf(dx, dy)
            var best: Float = 0
            var idx = lo
            if lo + 1 < hi {
                if length > 0 {
                    let inv: Float = 1 / length
                    for k in (lo + 1)..<hi {
                        let q = pts[k % n]
                        let ux = a.x - q.x, uy = a.y - q.y
                        let cr = (uy * dx) - (ux * dy)
                        let d = abs(cr) * inv
                        if d > best { idx = k }
                        best = max(d, best)
                    }
                } else {
                    for k in (lo + 1)..<hi {
                        let q = pts[k % n]
                        let d = hypotf(q.x - a.x, q.y - a.y)
                        if d > best { idx = k }
                        best = max(d, best)
                    }
                }
            }
            if best > tol {
                keep[idx % n] = true
                dp(lo, idx)
                dp(idx, hi)
            }
        }
        keep[0] = true
        keep[n >> 1] = true
        dp(0, n >> 1)
        dp(n >> 1, n)
        return (0..<n).filter { keep[$0] }.map { pts[$0] }
    }

    /// The `merged` mask format: pieces ordered by their top-left vertex descending, bridged at their closest vertex
    /// pairs and walked as one ring.
    public static func merged(_ pieces: [[MiragePoint]]) -> [MiragePoint] {
        func scanKey(_ p: [MiragePoint]) -> (Float, Float) {
            guard let first = p.first else { return (0, 0) }
            var x = first.x, y = first.y
            for q in p.dropFirst() {
                if q.y < y { x = q.x; y = q.y } else if q.y == y && q.x < x { x = q.x }
            }
            return (y, x)
        }
        let keys = pieces.map(scanKey)
        func less(_ a: (Float, Float), _ b: (Float, Float)) -> Bool { a.0 < b.0 || (a.0 == b.0 && a.1 < b.1) }
        let idx = pieces.indices.sorted { i, j in
            if less(keys[j], keys[i]) { return true }
            if less(keys[i], keys[j]) { return false }
            return i < j
        }
        var ordered = idx.map { pieces[$0] }
        let n = ordered.count
        if n <= 1 { return n == 1 ? ordered[0] : [] }
        var bridges = [[Int]](repeating: [], count: n)
        for i in 1..<n {
            var best = Float.greatestFiniteMagnitude
            var a = 0, b = 0
            for (ia, pa) in ordered[i - 1].enumerated() {
                for (ib, pb) in ordered[i].enumerated() {
                    let dx = pa.x - pb.x, dy = pa.y - pb.y
                    let d = (dx * dx) + (dy * dy)
                    if d < best { best = d; a = ia; b = ib }
                }
            }
            bridges[i - 1].append(a)
            bridges[i].append(b)
        }
        var parts: [[MiragePoint]] = []
        for k in 0..<n {
            var br = bridges[k]
            var pts = ordered[k]
            if br.count == 2 && br[0] > br[1] {
                pts.reverse()
                br = br.map { pts.count - 1 - $0 }
            }
            let r = br[0]
            pts = Array(pts[r...] + pts[..<r])
            pts.append(pts[0])
            ordered[k] = pts
            if k == 0 || k == n - 1 {
                parts.append(pts)
            } else {
                parts.append(Array(pts[0..<(br[1] - br[0] + 1)]))
            }
        }
        if n >= 3 {
            for k in stride(from: n - 2, through: 1, by: -1) {
                let b0 = bridges[k][0], b1 = bridges[k][1]
                parts.append(Array(ordered[k][abs(b1 - b0)...]))
            }
        }
        return parts.flatMap { $0 }
    }

    /// `lines_polygon` (0xc3570): flat `[x,y,...]` in 0..1000 output units; the first vertex scales as (p*s)*k, the
    /// others as (p*k)*s, as the engine multiplies.
    public static func polygon(_ pts: [MiragePoint], _ g: MirageGrounding) -> [UInt8] {
        let k: Float = 1000.0 / Float(g.maskRes)
        var vals: [String] = []
        vals.reserveCapacity(pts.count * 2)
        for (i, p) in pts.enumerated() {
            let scaledX: Float, scaledY: Float
            if i == 0 {
                scaledX = (p.x * g.sx) * k; scaledY = (p.y * g.sy) * k
            } else {
                scaledX = (p.x * k) * g.sx; scaledY = (p.y * k) * g.sy
            }
            vals.append(String(MirageLines.roundAway(Float.minimum(scaledX, 1000))))
            vals.append(String(MirageLines.roundAway(Float.minimum(scaledY, 1000))))
        }
        return Array(("[" + vals.joined(separator: ",") + "]").utf8)
    }

    static func ceilInt(_ v: Float) -> Int {
        if v.isNaN { return 0 }
        let r = Double(v).rounded(.up)
        return r >= 9.2e18 ? Int.max / 2 : (r <= -9.2e18 ? Int.min / 2 : Int(r))
    }

    static func floorInt(_ v: Float) -> Int {
        if v.isNaN { return 0 }
        let r = Double(v).rounded(.down)
        return r >= 9.2e18 ? Int.max / 2 : (r <= -9.2e18 ? Int.min / 2 : Int(r))
    }
}
