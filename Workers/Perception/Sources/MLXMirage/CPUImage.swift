// SPDX-License-Identifier: MIT
import Foundation

/// The engine's image preprocessing, uint8-exact: letterbox geometry, `mirage_resize` (area / integer blocks / Q11
/// bilinear) and the 512x512 canvas. Images are packed RGB bytes, row-major, no padding (`width * 3` per row).
public enum MirageImage {
    public static let canvasSide = 512, shift = 5

    /// `vision_letterbox` (0x8e2bc) geometry: content size (multiples of 32 in [32, 512]) placed top-left on the canvas.
    public static func letterboxSize(width w: Int, height h: Int, canvas: Int = canvasSide, shift: Int = shift) -> (width: Int, height: Int) {
        let a = 1 << shift
        let scale = min(Double(canvas) / Double(max(w, 1)), Double(canvas) / Double(max(h, 1)))
        func side(_ n: Int) -> Int {
            let t = scale * Double(n)
            var v = min(Int((t / Double(a)).rounded(.up)) << shift, canvas)
            if v < 1 || Double(v) / max(t, 1e-6) > 1.08 { v = max(a, Int((t / Double(a)).rounded(.down)) << shift) }
            return v
        }
        return (side(w), side(h))
    }

    /// `vision_letterbox`: the 512x512x3 canvas filled with 128 and the resized image written top-left
    /// (`down = newW < w || newH < h`). Returns the canvas and the content size.
    public static func canvas(rgb: [UInt8], width w: Int, height h: Int) -> (canvas: [UInt8], width: Int, height: Int) {
        let (nw, nh) = letterboxSize(width: w, height: h)
        let content = resize(rgb, width: w, height: h, toWidth: nw, toHeight: nh, down: nw < w || nh < h)
        let side = canvasSide
        var out = [UInt8](repeating: 128, count: side * side * 3)
        for y in 0..<nh {
            out.replaceSubrange((y * side * 3)..<(y * side * 3 + nw * 3), with: content[(y * nw * 3)..<((y + 1) * nw * 3)])
        }
        return (out, nw, nh)
    }

    /// `whistle::mirage_resize` (0x8f238): path selection between copy, `resize_blocks`, `resize_area` and
    /// `resize_linear` (plain or INTER_AREA-rule taps).
    public static func resize(_ src: [UInt8], width w: Int, height h: Int, toWidth dw: Int, toHeight dh: Int, down: Bool) -> [UInt8] {
        precondition(src.count >= w * h * 3 && w > 0 && h > 0 && dw > 0 && dh > 0)
        if w == dw && h == dh { return Array(src[0..<(w * h * 3)]) }
        let fx = Double(w) / Double(dw), fy = Double(h) / Double(dh)
        let ix = fx.rounded(.toNearestOrEven), iy = fy.rounded(.toNearestOrEven)
        let bothInt = abs(fx - ix) < 0x1p-52 && abs(fy - iy) < 0x1p-52
        let area = down || (bothInt && ix == 2 && iy == 2)
        if !(area && fx >= 1 && fy >= 1) { return resizeLinear(src, w, h, dw, dh, areaMode: area) }
        if bothInt { return resizeBlocks(src, w, h, Int(ix), Int(iy)) }
        return resizeArea(src, w, h, dw, dh)
    }

    /// `whistle::area_taps` (0x9066c) = OpenCV `computeResizeAreaTab`: (dst, src, float weight) in tap order.
    static func areaTaps(_ srcN: Int, _ dstN: Int, _ scale: Double) -> [(Int, Int, Float)] {
        var taps: [(Int, Int, Float)] = []
        for dx in 0..<dstN {
            let f1 = Double(dx) * scale, f2 = f1 + scale
            let cw = min(scale, Double(srcN) - f1)
            var sx1 = Int(f1.rounded(.up))
            let sx2 = min(Int(f2.rounded(.down)), srcN - 1)
            sx1 = min(sx1, sx2)
            if Double(sx1) - f1 > 1e-3 { taps.append((dx, sx1 - 1, Float((Double(sx1) - f1) / cw))) }
            if sx1 < sx2 { for sx in sx1..<sx2 { taps.append((dx, sx, Float(1.0 / cw))) } }
            if f2 - Double(sx2) > 1e-3 { taps.append((dx, sx2, Float(min(min(f2 - Double(sx2), 1.0), cw) / cw))) }
        }
        return taps
    }

    /// `whistle::resize_area` (0x8f418): horizontal then vertical float32 passes (mul then add, tap order),
    /// round half-even, clamp.
    static func resizeArea(_ src: [UInt8], _ w: Int, _ h: Int, _ dw: Int, _ dh: Int) -> [UInt8] {
        let tx = areaTaps(w, dw, Double(w) / Double(dw)), ty = areaTaps(h, dh, Double(h) / Double(dh))
        var hb = [Float](repeating: 0, count: h * dw * 3)
        for y in 0..<h {
            let row = y * w * 3, orow = y * dw * 3
            for (dx, sx, wt) in tx {
                for c in 0..<3 { hb[orow + dx * 3 + c] += Float(src[row + sx * 3 + c]) * wt }
            }
        }
        var acc = [Float](repeating: 0, count: dh * dw * 3)
        for (dy, sy, wt) in ty {
            let o = dy * dw * 3, r = sy * dw * 3
            for k in 0..<(dw * 3) { acc[o + k] += hb[r + k] * wt }
        }
        return acc.map { UInt8(min(max($0.rounded(.toNearestOrEven), 0), 255)) }
    }

    /// `whistle::resize_blocks` (0x8fd88): integer box sums; 2x2 as `(sum + 2) >> 2`, other factors as
    /// `rint(float(sum) * (1 / float(fx * fy)))`.
    static func resizeBlocks(_ src: [UInt8], _ w: Int, _ h: Int, _ fx: Int, _ fy: Int) -> [UInt8] {
        let dh = h / fy, dw = w / fx
        var out = [UInt8](repeating: 0, count: dh * dw * 3)
        let inv: Float = 1 / Float(fx * fy)
        for oy in 0..<dh {
            for ox in 0..<dw {
                for c in 0..<3 {
                    var s = 0
                    for yy in 0..<fy { for xx in 0..<fx { s += Int(src[((oy * fy + yy) * w + ox * fx + xx) * 3 + c]) } }
                    let v: Int
                    if fx == 2 && fy == 2 { v = (s + 2) >> 2 } else { v = Int((Float(s) * inv).rounded(.toNearestOrEven)) }
                    out[(oy * dw + ox) * 3 + c] = UInt8(min(max(v, 0), 255))
                }
            }
        }
        return out
    }

    /// `whistle::resize_taps(src, dst, area_mode, clamp)` (0x91374): Q11 index/weight tables.
    static func linearTaps(_ srcN: Int, _ dstN: Int, areaMode: Bool, clamp: Bool) -> (idx: [Int], w0: [Int], w1: [Int]) {
        let scale = Double(dstN) / Double(srcN)
        let inv = 1.0 / scale
        var idx = [Int](repeating: 0, count: dstN), w0 = idx, w1 = idx
        for d in 0..<dstN {
            var sx: Int, fx: Float
            if areaMode {
                sx = Int((Double(d) * inv).rounded(.down))
                fx = Float(Double(d + 1) - Double(sx + 1) * scale)
                fx = fx <= 0 ? 0 : fx - fx.rounded(.down)
            } else {
                let f = Float((Double(d) + 0.5) * inv - 0.5)
                sx = Int(f.rounded(.down))
                fx = f - f.rounded(.down)
            }
            if clamp {
                if sx < 0 { fx = 0; sx = 0 }
                if sx >= srcN - 1 { fx = 0; sx = srcN - 1 }
            }
            idx[d] = sx
            let a: Float = 2048 * fx
            w0[d] = Int((2048 - a).rounded(.toNearestOrEven))
            w1[d] = Int(a.rounded(.toNearestOrEven))
        }
        return (idx, w0, w1)
    }

    /// `whistle::resize_linear` (0x8f9ec): OpenCV fixed-point bilinear (Q11 horizontal ints, then
    /// `((h0>>4)*w0>>16) + ((h1>>4)*w1>>16) + 2 >> 2`, clamp).
    static func resizeLinear(_ src: [UInt8], _ w: Int, _ h: Int, _ dw: Int, _ dh: Int, areaMode: Bool) -> [UInt8] {
        let xt = linearTaps(w, dw, areaMode: areaMode, clamp: true)
        let yt = linearTaps(h, dh, areaMode: areaMode, clamp: false)
        var hb = [Int](repeating: 0, count: h * dw * 3)
        for y in 0..<h {
            for x in 0..<dw {
                let s0 = xt.idx[x], s1 = min(xt.idx[x] + 1, w - 1)
                for c in 0..<3 {
                    hb[(y * dw + x) * 3 + c] = xt.w0[x] * Int(src[(y * w + s0) * 3 + c]) + xt.w1[x] * Int(src[(y * w + s1) * 3 + c])
                }
            }
        }
        var out = [UInt8](repeating: 0, count: dh * dw * 3)
        for y in 0..<dh {
            let r0 = min(max(yt.idx[y], 0), h - 1), r1 = min(max(yt.idx[y] + 1, 0), h - 1)
            for k in 0..<(dw * 3) {
                let a = ((hb[r0 * dw * 3 + k] >> 4) * yt.w0[y]) >> 16
                let b = ((hb[r1 * dw * 3 + k] >> 4) * yt.w1[y]) >> 16
                out[y * dw * 3 + k] = UInt8(min(max((a + b + 2) >> 2, 0), 255))
            }
        }
        return out
    }
}
