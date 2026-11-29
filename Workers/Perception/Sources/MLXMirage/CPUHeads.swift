// SPDX-License-Identifier: MIT
import Foundation

/// The CPU side of Mirage's heads: peak picking, box conventions, the cell selections of object masks and slot
/// pooling, slot Fourier features, the OCR reader's crop/window split and greedy CTC. All float32 in the engine's
/// op order (models/mirage/log/001-port.md). Boxes are canvas-1000 units of the 512 px letterbox canvas.
public enum MirageGrid {
    public static let canvas = 512, denseGrid = 64, maskGrid = 128, topGrid = 16
    public static let maxDetections = 64, maxRegions = 32
    public static let readHeight = 48, readWidth = 320, readOverlap = 96, readFill: UInt8 = 127

    /// `whistle::Engine::vision_peaks(kind, max_n, conf)` (0xa4630) on the dense head output `dense` [4096 * 10]
    /// (cells row-major over the 64x64 grid). Kind 0 objects, kind 1 text lines. Returns boxes in reading order.
    public static func peaks(dense: [Float], kind: Int, maxCount: Int, conf: Float, contentHeight ch: Int, contentWidth cw: Int) -> [MirageBox] {
        let gridSide = denseGrid, cellCount = gridSide * gridSide, channels = 10
        precondition(dense.count >= cellCount * channels)
        var heat = [Float](repeating: 0, count: cellCount)
        for i in 0..<cellCount { heat[i] = 1 / (1 + expf(-dense[i * channels + kind])) }
        let st = canvas / gridSide
        let nr = (ch + st - 1) / st, nc = (cw + st - 1) / st
        var pk = [Float](repeating: 0, count: cellCount)
        for r in 0..<gridSide {
            for c in 0..<gridSide {
                let i = r * gridSide + c
                if r >= nr || c >= nc { pk[i] = -1; continue }
                var m: Float = -1
                for dy in -1...1 {
                    for dx in -1...1 {
                        let y = r + dy, x = c + dx
                        if y >= 0, y < gridSide, x >= 0, x < gridSide { m = max(m, heat[y * gridSide + x]) }
                    }
                }
                if heat[i] == m { pk[i] = heat[i] }
            }
        }
        let order = (0..<cellCount).sorted { a, b in
            let pa = pk[a], pb = pk[b]
            if pa.isNaN != pb.isNaN { return pb.isNaN }
            if pa != pb && !pa.isNaN { return pa > pb }
            return a < b
        }
        let limit = min(cellCount, max(maxDetections, maxRegions), maxCount)
        let scale: Float = (1 / Float(gridSide)) * 1000
        let limX: Float = (Float(cw) * 1000) * (1 / Float(canvas))
        let limY: Float = (Float(ch) * 1000) * (1 / Float(canvas))
        var boxes: [MirageBox] = []
        for i in order.prefix(max(limit, 0)) {
            if !(pk[i] >= conf) { continue }
            let r = i / gridSide, c = i % gridSide
            let o = i * channels
            let cx = dense[o + 6 + 2 * kind] + Float(c), cy = dense[o + 7 + 2 * kind] + Float(r)
            let hw = abs(dense[o + 2 + 2 * kind]) * 0.5, hh = abs(dense[o + 3 + 2 * kind]) * 0.5
            func fit(_ v: Float, _ lim: Float) -> Float { min(max(v * scale, 0), lim) }
            boxes.append(MirageBox(x0: fit(cx - hw, limX), y0: fit(cy - hh, limY), x1: fit(cx + hw, limX), y1: fit(cy + hh, limY), score: pk[i]))
        }
        let keys = boxes.map { b -> Float in
            let ky = ((b.y0 + b.y1) * 0.008).rounded(.down)
            let kx = (b.x0 + b.x1) * 0.5
            return kx.addingProduct(ky, 10000) // fmla: fused
        }
        let sorted = boxes.indices.sorted { keys[$0] < keys[$1] || (!(keys[$1] < keys[$0]) && $0 < $1) }
        return sorted.map { boxes[$0] }
    }

    /// `whistle::Engine::vision_ground` (0xa330c): objects = peaks(0, max_objects, conf), text lines =
    /// peaks(1, max_text_lines, text_conf); option counts 0 mean the engine caps 64 / 32.
    public static func ground(dense: [Float], contentHeight ch: Int, contentWidth cw: Int, options: MirageOptions) -> (objects: [MirageBox], lines: [MirageBox]) {
        let mo = options.maxObjects > 0 ? min(options.maxObjects, maxDetections) : maxDetections
        let mt = options.maxTextLines > 0 ? min(options.maxTextLines, maxRegions) : maxRegions
        return (
            peaks(dense: dense, kind: 0, maxCount: mo, conf: options.conf, contentHeight: ch, contentWidth: cw),
            peaks(dense: dense, kind: 1, maxCount: mt, conf: options.textConf, contentHeight: ch, contentWidth: cw)
        )
    }

    /// The rounded, normalised box and its centre cell at grid G, as `object_mask` (0xa8ef8) and `vision_box_pool`
    /// (0xade90) compute them: n = rint(v) * 0.001, centre = trunc((n0 + n2) * G/2) clamped to [0, G-1].
    public static func boxCells(_ box: MirageBox, grid gridSide: Int) -> (n: [Float], cx: Int, cy: Int) {
        let n = [box.x0, box.y0, box.x1, box.y1].map { $0.rounded(.toNearestOrEven) * Float(0.001) }
        let half = Float(gridSide) / 2
        return (n, clampTrunc((n[0] + n[2]) * half, gridSide - 1), clampTrunc((n[1] + n[3]) * half, gridSide - 1))
    }

    /// The dense-feature cell of a slot as `vision_slot` (0xae6e0) computes it: trunc(((rint(x0) + rint(x1)) * 0.001)
    /// * 32) clamped to [0, 63]. (ref_heads uses boxCells here; the two orders can differ only at exact cell borders.)
    public static func slotCell(_ box: MirageBox) -> (cx: Int, cy: Int) {
        let gridSide = denseGrid
        let half = Float(gridSide) / 2
        let r = [box.x0, box.y0, box.x1, box.y1].map { $0.rounded(.toNearestOrEven) }
        return (clampTrunc(((r[2] + r[0]) * Float(0.001)) * half, gridSide - 1), clampTrunc(((r[3] + r[1]) * Float(0.001)) * half, gridSide - 1))
    }

    static func clampTrunc(_ v: Float, _ hi: Int) -> Int {
        let t: Int = v.isNaN ? 0 : (v >= 2147483648.0 ? 2147483647 : (v <= -2147483648.0 ? -2147483648 : Int(v))) // fcvtzs saturates
        return min(max(t, 0), hi)
    }

    /// Cells of an R x R grid whose centres ((i + 0.5) / R) lie inside the rounded box (inclusive), plus the centre cell.
    static func cells(_ box: MirageBox, grid gridSide: Int, allowed: ((Int) -> Bool)?) -> [Int] {
        let (n, cx, cy) = boxCells(box, grid: gridSide)
        let inv: Float = 1 / Float(gridSide)
        let cen = (0..<gridSide).map { (Float($0) + 0.5) * inv }
        var out: [Int] = []
        for r in 0..<gridSide {
            let iy = cen[r] >= n[1] && cen[r] <= n[3]
            for c in 0..<gridSide {
                let i = r * gridSide + c
                let inBox = iy && cen[c] >= n[0] && cen[c] <= n[2] && (allowed?(i) ?? true)
                if inBox || (r == cy && c == cx) { out.append(i) }
            }
        }
        return out
    }

    /// `object_mask(i)` (0xa8ef8) cell selection: indices (row-major) of the 128x128 mask cells that receive
    /// sigmoid(proto . coef); every other cell is 0. The coefficient patch centre is `boxCells(box, grid: 64)`.
    public static func maskCells(_ box: MirageBox) -> [Int] { cells(box, grid: maskGrid, allowed: nil) }

    /// `vision_box_pool` (0xade90) cell selection: 16x16 top-grid cells inside the box whose content mask
    /// (Engine+0x13e8) is set, plus the box centre cell; the pooled feature is their mean.
    public static func poolCells(_ box: MirageBox, contentMask: [UInt8]) -> [Int] {
        cells(box, grid: topGrid, allowed: { contentMask[$0] != 0 })
    }

    /// pi/1000 as the engine stores it (0x3b4de32f at vision_slot +0x16c; one ulp above the nearest float to 0.0031415927).
    public static let fourierBase = Float(bitPattern: 0x3b4d_e32f)

    /// Slot Fourier features of `vision_slot` (0xae6e0): for v in rint(x0), rint(y0), rint(x1), rint(y1):
    /// sin(v * fourierBase * 2^k), k = 0..7, then cos of the same (64 floats; the engine calls `__sincosf_stret`).
    public static func fourier(_ box: MirageBox) -> [Float] {
        var out: [Float] = []
        out.reserveCapacity(64)
        for v in [box.x0, box.y0, box.x1, box.y1] {
            let r = v.rounded(.toNearestOrEven)
            let a = (0..<8).map { r * (fourierBase * Float(1 << $0)) }
            let sc = a.map(sincos)
            out += sc.map(\.sin)
            out += sc.map(\.cos)
        }
        return out
    }

    /// The engine's `__sincosf_stret` (Apple libm; its bits differ from `sinf`/`cosf` on about 5 % of slot arguments).
    static func sincos(_ a: Float) -> (sin: Float, cos: Float) {
        #if canImport(Darwin)
            let r = __sincosf_stret(a)
            return (r.__sinval, r.__cosval)
        #else
            return (sinf(a), cosf(a))
        #endif
    }

    /// `vision_read` crop (0xa34f4): the region box's pixel rectangle in the ORIGINAL image (double maths) and its
    /// `mirage_resize` to height 48 (`down = crop height > 48`). Returns the crop bytes, its width and the rectangle.
    public static func regionCrop(rgb: [UInt8], width w: Int, height h: Int, box: MirageBox, contentWidth cw: Int, contentHeight ch: Int)
        -> (crop: [UInt8], width: Int, rect: (x0: Int, y0: Int, x1: Int, y1: Int))
    {
        let d8 = Double(canvas) / Double(cw), d12 = Double(canvas) / Double(ch)
        func nrm(_ v: Float, _ d: Double) -> Double { min(max(d * Double(v), 0.0), 1000.0).rounded(.toNearestOrEven) }
        let x0 = min(w - 1, Int(nrm(box.x0, d8) * Double(w) / 1000.0))
        let y0 = min(h - 1, Int(nrm(box.y0, d12) * Double(h) / 1000.0))
        let x1 = min(max(Int((nrm(box.x1, d8) * Double(w) / 1000.0).rounded(.up)), x0 + 1), w)
        let y1 = min(max(Int((nrm(box.y1, d12) * Double(h) / 1000.0).rounded(.up)), y0 + 1), h)
        let cwid = x1 - x0, chgt = y1 - y0
        let rw = readerStripWidth(cropWidth: cwid, cropHeight: chgt)
        var sub = [UInt8](repeating: 0, count: cwid * chgt * 3)
        for y in 0..<chgt {
            sub.replaceSubrange((y * cwid * 3)..<((y + 1) * cwid * 3), with: rgb[((y0 + y) * w + x0) * 3..<((y0 + y) * w + x1) * 3])
        }
        let crop = MirageImage.resize(sub, width: cwid, height: chgt, toWidth: rw, toHeight: readHeight, down: chgt > readHeight)
        return (crop, rw, (x0, y0, x1, y1))
    }

    /// Longest reader strip Arsenal reads (the engine has no cap): 8,192 columns, 37 windows. A thinner, longer line is
    /// squeezed to this width rather than read as thousands of windows.
    public static let maxStripWidth = 8192

    /// Width of a text line resized to the reader's 48-pixel height: rint(48 * width / height), at least 1, at most
    /// `maxStripWidth`.
    public static func readerStripWidth(cropWidth: Int, cropHeight: Int) -> Int {
        let width = (Double(readHeight * cropWidth) / Double(max(cropHeight, 1))).rounded(.toNearestOrEven)
        return Int(min(max(width, 1), Double(maxStripWidth)))
    }

    /// `line_ids` (0xaabc8) window split: [48, 320, 3] buffers filled with 127, the next min(width - offset, 320) crop
    /// columns copied in, step 320 - 96 = 224, last window once offset + 320 >= width.
    public static func readerWindows(crop: [UInt8], width: Int) -> [(offset: Int, buffer: [UInt8])] {
        var out: [(Int, [UInt8])] = []
        var off = 0
        while true {
            var buf = [UInt8](repeating: readFill, count: readHeight * readWidth * 3)
            let n = min(width - off, readWidth)
            if n > 0 {
                for y in 0..<readHeight {
                    buf.replaceSubrange(
                        (y * readWidth * 3)..<(y * readWidth * 3 + n * 3),
                        with: crop[((y * width + off) * 3)..<((y * width + off + n) * 3)])
                }
            }
            out.append((off, buf))
            if off + readWidth >= width { return out }
            off += readWidth - readOverlap
        }
    }

    /// `window_ids` (0xac124): per-frame argmax (first maximum) over the frames kept from one window's logits
    /// [frames * classes]: start 0 for the first window else frames*48/320, end frames - trim unless this is the last
    /// window, then ceil((width - offset) * frames / 320). Returns the ids and whether this was the last window.
    public static func windowIds(logits: [Float], frames: Int = 80, classes: Int = 307, offset off: Int, width: Int) -> (ids: [Int], done: Bool) {
        let trim = frames * 48 / readWidth
        let start = off == 0 ? 0 : trim
        let last = off + readWidth >= width
        let end = !last ? frames - trim : ((width - off) * frames + readWidth - 1) / readWidth
        var ids: [Int] = []
        if start < end {
            for t in start..<end {
                var best = 0
                for k in 1..<classes where logits[t * classes + k] > logits[t * classes + best] { best = k }
                ids.append(best)
            }
        }
        return (ids, last)
    }

    /// The greedy CTC decode of `vision_read` (0xa39b0..0xa3a50): drop an id equal to the previous frame's (blanks
    /// included), blank 0 and ids beyond the table; id k -> code point table[k - 1] (`.cact` position 804).
    public static func ctc(ids: [Int], table: [Int]) -> String {
        var scalars = String.UnicodeScalarView()
        var prev = 0
        for i in ids {
            if i != prev, i >= 1, i <= table.count {
                scalars.append(Unicode.Scalar(UInt32(truncatingIfNeeded: table[i - 1])) ?? "\u{fffd}")
            }
            prev = i
        }
        return String(scalars)
    }
}
