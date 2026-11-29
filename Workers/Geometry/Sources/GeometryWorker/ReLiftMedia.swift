// SPDX-License-Identifier: MIT
import AVFoundation
import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import IntegrationKit
import ArsenalWire

/// Video frames for ReLift: upright RGB bytes, one frame decoded at a time, and the preview of projected tracks.
enum ReLiftMedia {
    struct Frame {
        let rgb: [UInt8] // H * W * 3, upright as a player shows it
        let width: Int, height: Int
        let time: Double // presentation time, seconds
        let index: Int // index in the source video
    }

    static func wait<T>(_ body: @escaping () async throws -> T) throws -> T {
        let semaphore = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var result: Result<T, Error>?
        Task.detached {
            do { result = .success(try await body()) } catch { result = .failure(error) }
            semaphore.signal()
        }
        semaphore.wait()
        return try result!.get()
    }

    /// Quarter turns a track transform applies (0...3, clockwise), or nil for a mirrored or skewed transform.
    static func quarterTurns(_ t: CGAffineTransform) -> Int? {
        let a = Int(t.a.rounded()), b = Int(t.b.rounded()), c = Int(t.c.rounded()), d = Int(t.d.rounded())
        switch (a, b, c, d) {
        case (1, 0, 0, 1): return 0
        case (0, 1, -1, 0): return 1
        case (-1, 0, 0, -1): return 2
        case (0, -1, 1, 0): return 3
        default: return nil
        }
    }

    /// `[H * W * 3]` RGB turned clockwise by `turns` quarter turns.
    static func rotate(_ rgb: [UInt8], width w: Int, height h: Int, turns: Int) -> (rgb: [UInt8], width: Int, height: Int) {
        guard turns % 4 != 0 else { return (rgb, w, h) }
        let ow = turns % 2 == 1 ? h : w, oh = turns % 2 == 1 ? w : h
        var out = [UInt8](repeating: 0, count: rgb.count)
        for y in 0..<h {
            for x in 0..<w {
                let (ox, oy): (Int, Int)
                switch turns % 4 {
                case 1: (ox, oy) = (h - 1 - y, x)
                case 2: (ox, oy) = (w - 1 - x, h - 1 - y)
                default: (ox, oy) = (y, w - 1 - x)
                }
                let s = (y * w + x) * 3, o = (oy * ow + ox) * 3
                out[o] = rgb[s]; out[o + 1] = rgb[s + 1]; out[o + 2] = rgb[s + 2]
            }
        }
        return (out, ow, oh)
    }

    /// Frames `start, start + step, …` (at most `count`), upright.
    static func frames(_ url: URL, start: Int, step: Int, count: Int, cancellation: NativeCancellation) throws -> [Frame] {
        let reader = try wait { try await NativeVideoReader(url: url) }
        defer { reader.cancel() }
        guard let turns = quarterTurns(reader.transform) else {
            throw WorkerFailure(code: "invalid_request", message: "The video is mirrored; ReLift reads upright or rotated videos only.")
        }
        var out: [Frame] = [], index = 0
        while out.count < count, let sample = try reader.next() {
            try cancellation.check()
            defer { index += 1 }
            guard index >= start, (index - start) % step == 0 else { continue }
            guard let buffer = CMSampleBufferGetImageBuffer(sample) else { throw WorkerFailure(code: "invalid_request", message: "A video frame has no pixels.") }
            let time = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sample))
            let (rgb, w, h) = try bgraToRGB(buffer)
            let upright = rotate(rgb, width: w, height: h, turns: turns)
            if let first = out.first, first.width != upright.width || first.height != upright.height {
                throw WorkerFailure(code: "invalid_request", message: "Video frames change size.")
            }
            out.append(Frame(rgb: upright.rgb, width: upright.width, height: upright.height, time: time.isFinite ? time : 0, index: index))
        }
        return out
    }

    static func bgraToRGB(_ buffer: CVPixelBuffer) throws -> ([UInt8], Int, Int) {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer), row = CVPixelBufferGetBytesPerRow(buffer)
        guard CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_32BGRA, let base = CVPixelBufferGetBaseAddress(buffer), w > 0, h > 0 else {
            throw WorkerFailure(code: "invalid_request", message: "Video frames could not be read as BGRA.")
        }
        let bytes = base.assumingMemoryBound(to: UInt8.self)
        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        for y in 0..<h {
            let line = bytes + y * row
            for x in 0..<w {
                let o = (y * w + x) * 3
                rgb[o] = line[x * 4 + 2]; rgb[o + 1] = line[x * 4 + 1]; rgb[o + 2] = line[x * 4]
            }
        }
        return (rgb, w, h)
    }

    /// The preview: every frame with a sub-grid of the corrected tracks projected by that frame's camera; a filled dot
    /// where the tracker saw the point, a ring where ReLift filled it in. Colour = the point's place in frame 0.
    static func writePreview(
        to url: URL, frames: [Frame], points: [Float], observed: [Bool], count n: Int, query: [Float],
        poses: [[Float]], intrinsics: [[Float]], fps: Double, cancellation: NativeCancellation
    ) throws {
        guard let first = frames.first else { return }
        let t = frames.count, w = first.width & ~1, h = first.height & ~1
        guard w >= 16, h >= 16 else { return }
        let writer = try NativeVideoWriter(url: url, width: w, height: h)
        var done = false
        defer { if !done { writer.cancel() } }
        let colours = (0..<n).map { j -> CGColor in
            let hue = 0.5 * CGFloat(query[j * 2]) / CGFloat(first.width) + 0.5 * CGFloat(query[j * 2 + 1]) / CGFloat(first.height)
            return hsv(hue, 0.9, 1)
        }
        let radius = CGFloat(Swift.max(2, Swift.min(w, h) / 160))
        for f in 0..<t {
            try cancellation.check()
            var pixel: CVPixelBuffer?
            guard
                CVPixelBufferCreate(
                    nil, w, h, kCVPixelFormatType_32BGRA, [kCVPixelBufferCGImageCompatibilityKey: true, kCVPixelBufferCGBitmapContextCompatibilityKey: true] as CFDictionary, &pixel
                ) == kCVReturnSuccess,
                let pixel
            else { throw WorkerFailure(code: "invalid_model_output", message: "Cannot allocate a preview frame.") }
            CVPixelBufferLockBaseAddress(pixel, [])
            let base = CVPixelBufferGetBaseAddress(pixel)!.assumingMemoryBound(to: UInt8.self), row = CVPixelBufferGetBytesPerRow(pixel)
            let frame = frames[f]
            for y in 0..<h {
                for x in 0..<w {
                    let s = (y * frame.width + x) * 3, o = y * row + x * 4
                    // dimmed so the points read clearly
                    base[o] = UInt8(Int(frame.rgb[s + 2]) * 3 / 5); base[o + 1] = UInt8(Int(frame.rgb[s + 1]) * 3 / 5)
                    base[o + 2] = UInt8(Int(frame.rgb[s]) * 3 / 5); base[o + 3] = 255
                }
            }
            if let context = CGContext(
                data: base, width: w, height: h, bitsPerComponent: 8, bytesPerRow: row, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
            {
                context.translateBy(x: 0, y: CGFloat(h)); context.scaleBy(x: 1, y: -1)
                context.setLineWidth(Swift.max(1, radius / 2))
                let p = poses[f], k = intrinsics[f]
                for j in 0..<n {
                    let i = (j * t + f) * 3
                    let x = points[i], y = points[i + 1], z = points[i + 2]
                    let xc = p[0] * x + p[1] * y + p[2] * z + p[3], yc = p[4] * x + p[5] * y + p[6] * z + p[7], zc = p[8] * x + p[9] * y + p[10] * z + p[11]
                    guard zc > 1e-6 else { continue }
                    let u = CGFloat(k[0] * xc / zc + k[2]), v = CGFloat(k[4] * yc / zc + k[5])
                    guard u.isFinite, v.isFinite, u > -radius, v > -radius, u < CGFloat(w) + radius, v < CGFloat(h) + radius else { continue }
                    let rect = CGRect(x: u - radius, y: v - radius, width: 2 * radius, height: 2 * radius)
                    if observed[j * t + f] {
                        context.setFillColor(colours[j]); context.fillEllipse(in: rect)
                    } else {
                        context.setStrokeColor(colours[j]); context.strokeEllipse(in: rect)
                    }
                }
            }
            CVPixelBufferUnlockBaseAddress(pixel, [])
            try writer.append(pixel, time: CMTime(value: CMTimeValue(f * 1000), timescale: CMTimeScale(Swift.max(1, (fps * 1000).rounded()))), cancellation: cancellation)
        }
        try wait { try await writer.finish() }
        done = true
    }

    static func hsv(_ h: CGFloat, _ s: CGFloat, _ v: CGFloat) -> CGColor {
        let hh = (h.truncatingRemainder(dividingBy: 1)) * 6, i = Int(hh), f = hh - CGFloat(i)
        let p = v * (1 - s), q = v * (1 - s * f), t = v * (1 - s * (1 - f))
        let (r, g, b): (CGFloat, CGFloat, CGFloat)
        switch i % 6 {
        case 0: (r, g, b) = (v, t, p)
        case 1: (r, g, b) = (q, v, p)
        case 2: (r, g, b) = (p, v, t)
        case 3: (r, g, b) = (p, q, v)
        case 4: (r, g, b) = (t, p, v)
        default: (r, g, b) = (v, p, q)
        }
        return CGColor(srgbRed: r, green: g, blue: b, alpha: 1)
    }
}
