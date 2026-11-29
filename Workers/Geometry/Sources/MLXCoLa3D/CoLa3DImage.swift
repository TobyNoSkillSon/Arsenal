// SPDX-License-Identifier: MIT
import CoreGraphics
import Foundation
import MLX
import MLXNN
import MLXTrellis
import ArsenalWire

/// CoLa3D's `SingleImageDataset.read_cond_image`: square crop around the alpha > 0 box (int() of the float box), one
/// Pillow-LANCZOS resize of the RGBA crop to 512 (premultiplied, as Pillow resizes RGBA), RGB × alpha, ImageNet
/// normalization. The 1024 condition is the bilinear (align_corners=False) upsample of that 512 tensor.
public enum CoLa3DImage {
    public static func pixels(_ image: CGImage, size: Int = 512) throws -> MLXArray {
        guard image.colorSpace?.model == .rgb, image.width > 0, image.height > 0, image.width <= 16384, image.height <= 16384,
            let context = CGContext(
                data: nil, width: image.width, height: image.height, bitsPerComponent: 8, bytesPerRow: image.width * 4,
                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue)
        else { throw invalid() }
        context.setBlendMode(.copy)
        context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        guard let data = context.data else { throw invalid() }
        let w = image.width, h = image.height
        let rgba = Array(UnsafeBufferPointer(start: data.assumingMemoryBound(to: UInt8.self), count: w * h * 4))
        var minX = w, minY = h, maxX = -1, maxY = -1, opaque = true
        for y in 0..<h {
            for x in 0..<w {
                let a = rgba[(y * w + x) * 4 + 3]
                if a < 255 { opaque = false }
                if a > 0 { minX = Swift.min(minX, x); minY = Swift.min(minY, y); maxX = Swift.max(maxX, x); maxY = Swift.max(maxY, y) }
            }
        }
        guard !opaque, maxX >= minX, maxY >= minY else { throw invalid() }
        let box = cropBox(minX: minX, minY: minY, maxX: maxX, maxY: maxY)
        let cw = Swift.max(1, box.x1 - box.x0), ch = Swift.max(1, box.y1 - box.y0)
        var crop = [UInt8](repeating: 0, count: cw * ch * 4)
        for y in 0..<ch {
            for x in 0..<cw {
                let sx = box.x0 + x, sy = box.y0 + y
                guard sx >= 0, sx < w, sy >= 0, sy < h else { continue }
                for c in 0..<4 { crop[(y * cw + x) * 4 + c] = rgba[(sy * w + sx) * 4 + c] }
            }
        }
        let resized = TrellisResample.resize(crop, width: cw, height: ch, channels: 4, targetWidth: size, targetHeight: size, filter: .lanczos)
        let mean: [Float] = [0.485, 0.456, 0.406], std: [Float] = [0.229, 0.224, 0.225]
        var values = [Float](repeating: 0, count: size * size * 3)
        for p in 0..<(size * size) {
            // premultiplied bytes are rgb·alpha already
            for c in 0..<3 { values[c * size * size + p] = (Float(resized[p * 4 + c]) / 255 - mean[c]) / std[c] }
        }
        return MLXArray(values, [1, 3, size, size])
    }

    /// `_crop_bbox_from_alpha`: centre ± half of the larger inclusive extent, each end truncated by int().
    public static func cropBox(minX: Int, minY: Int, maxX: Int, maxY: Int) -> (x0: Int, y0: Int, x1: Int, y1: Int) {
        let cx = Double(minX + maxX) / 2, cy = Double(minY + maxY) / 2
        let half = Double(Swift.max(maxX - minX, maxY - minY)) / 2
        return (Int(cx - half), Int(cy - half), Int(cx + half), Int(cy + half))
    }

    /// F.interpolate(mode="bilinear", align_corners=False) of [1, 3, s, s] to [1, 3, size, size].
    public static func upsample(_ pixels: MLXArray, to size: Int) -> MLXArray {
        let scale = Float(size) / Float(pixels.dim(2))
        let nhwc = pixels.transposed(0, 2, 3, 1).asType(.float32)
        let up = Upsample(scaleFactor: .float(scale), mode: .linear(alignCorners: false))(nhwc)
        return up.transposed(0, 3, 1, 2)
    }

    static func invalid() -> WorkerFailure {
        WorkerFailure(
            code: "invalid_request",
            message: "CoLa3D needs a background-removed RGBA picture of the scene's objects (transparent background). Run remove_background first.")
    }
}
