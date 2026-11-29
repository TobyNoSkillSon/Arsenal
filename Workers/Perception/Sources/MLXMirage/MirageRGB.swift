// SPDX-License-Identifier: MIT
import CoreGraphics
import Foundation
import ImageIO

/// The image as the maker's Python wrapper hands it to the engine: `ImageOps.exif_transpose(img).convert("RGB")`,
/// i.e. 8-bit RGB in the file's own RGB space, EXIF orientation applied, alpha dropped without compositing.
public enum MirageRGB {
    public static func read(_ url: URL, maxPixels: Int = 16_000_000) throws -> (bytes: [UInt8], width: Int, height: Int) {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
            let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
            let width = properties[kCGImagePropertyPixelWidth] as? Int, let height = properties[kCGImagePropertyPixelHeight] as? Int,
            width > 0, height > 0, width <= maxPixels / height,
            let image = CGImageSourceCreateImageAtIndex(source, 0, [kCGImageSourceShouldCache: false] as CFDictionary)
        else { throw MirageError("Image is invalid or exceeds 16 megapixels.") }
        try checkShape(width: width, height: height)
        let orientation = (properties[kCGImagePropertyOrientation] as? NSNumber)?.intValue ?? 1
        let stored = try pixels(image)
        return orient(stored.bytes, width: stored.width, height: stored.height, orientation: orientation)
    }

    /// Widest accepted aspect ratio. The model fits each image into 512 x 512 with each side at least 32 pixels, so beyond
    /// 16:1 an image is already squashed; a 1 x 16,000,000 strip would make the resize buffers alone many GB.
    public static let maxAspect = 64

    /// Refuses images more than `maxAspect` times wider than tall or taller than wide.
    public static func checkShape(width: Int, height: Int) throws {
        guard width > 0, height > 0, max(width, height) <= maxAspect * min(width, height) else {
            throw MirageError("Image aspect ratio exceeds \(maxAspect):1.")
        }
    }

    /// Stored 8-bit RGB without resampling, drawn into the image's own RGB space when CoreGraphics can target it.
    static func pixels(_ image: CGImage) throws -> (bytes: [UInt8], width: Int, height: Int) {
        let srgb = CGColorSpace(name: CGColorSpace.sRGB)!
        var spaces = [srgb]
        var drawable = image
        if let own = image.colorSpace, own.model == .rgb {
            if own.supportsOutput { spaces = [own, srgb] } else { drawable = image.copy(colorSpace: srgb) ?? image }
        }
        let width = drawable.width, height = drawable.height
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let drawn = rgba.withUnsafeMutableBytes { buffer in
            spaces.contains { space in
                guard
                    let context = CGContext(
                        data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4, space: space,
                        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
                else { return false }
                context.interpolationQuality = .none
                context.setBlendMode(.copy)
                context.draw(drawable, in: CGRect(x: 0, y: 0, width: width, height: height))
                return true
            }
        }
        guard drawn else { throw MirageError("Cannot read image pixels.") }
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) { rgb[i * 3] = rgba[i * 4]; rgb[i * 3 + 1] = rgba[i * 4 + 1]; rgb[i * 3 + 2] = rgba[i * 4 + 2] }
        return (rgb, width, height)
    }

    /// EXIF orientation 1...8 applied to stored pixels (PIL `exif_transpose`).
    public static func orient(_ src: [UInt8], width w: Int, height h: Int, orientation: Int) -> (bytes: [UInt8], width: Int, height: Int) {
        guard (2...8).contains(orientation) else { return (src, w, h) }
        let swap = orientation >= 5
        let ow = swap ? h : w, oh = swap ? w : h
        var out = [UInt8](repeating: 0, count: ow * oh * 3)
        for y in 0..<oh {
            for x in 0..<ow {
                // (sx, sy): the stored pixel shown at output (x, y).
                let (sx, sy): (Int, Int)
                switch orientation {
                case 2: (sx, sy) = (w - 1 - x, y)
                case 3: (sx, sy) = (w - 1 - x, h - 1 - y)
                case 4: (sx, sy) = (x, h - 1 - y)
                case 5: (sx, sy) = (y, x)
                case 6: (sx, sy) = (y, h - 1 - x)
                case 7: (sx, sy) = (w - 1 - y, h - 1 - x)
                default: (sx, sy) = (w - 1 - y, x)
                }
                let o = (y * ow + x) * 3, s = (sy * w + sx) * 3
                out[o] = src[s]; out[o + 1] = src[s + 1]; out[o + 2] = src[s + 2]
            }
        }
        return (out, ow, oh)
    }
}
