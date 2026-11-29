// SPDX-License-Identifier: MIT
// SeedVR2's optimized VAE path (Arsenal fast path; ModelPrecision.FastPathGate admits it per Mac). Stock runs the
// causal VAE channels-first ([B,C,T,H,W]) and transposes every activation to channels-last and back around each
// convolution and group norm. This path keeps activations channels-last end to end ([B,T,H,W,C]: one transpose in, one
// out) and calls the same convolutions and the same float32 group norms on the same values, so its output is
// bit-identical to stock on this Mac (checked at load). A variant with in-place float32 group statistics was slower
// and not exact (models/seedvr2-3b/log/003-fast-path.md).
import Foundation
import MLX
import MLXFast
import MLXNN

enum VAEFastOps {
    /// Stock's group norm (float32, the same module and layout it sees there) with the SiLU that follows it.
    static func groupNorm(_ x: MLXArray, _ norm: GroupNorm, silu withSiLU: Bool) -> MLXArray {
        let h = norm(x.asType(.float32)).asType(VAEPrecision.dtype)
        return withSiLU ? silu(h) : h
    }

    /// [B,T,H,W,C] → norm over each frame (B·T batches), as `vaeGroupNorm` does.
    static func frameNorm(_ x: MLXArray, _ norm: GroupNorm, silu: Bool) -> MLXArray {
        let s = x.shape
        return groupNorm(x.reshaped([s[0] * s[1], s[2], s[3], s[4]]), norm, silu: silu).reshaped(s)
    }
}

extension CausalConv3d {
    /// Channels-last twin of `callAsFunction`: x and the result are [B,T,H,W,C].
    func channelsLast(_ xIn: MLXArray) -> MLXArray {
        var x = xIn
        var tPad = p.0
        if causalTemporal && k.0 > 1 {
            let causalPad = usePaddingCausal ? 2 * p.0 : k.0 - 1
            if causalPad > 0 { x = concatenated([repeated(x[0..., 0..<1], count: causalPad, axis: 1), x], axis: 1) }
            tPad = 0
        }
        return convGeneral(x.asType(weight.dtype), weight, strides: [s.0, s.1, s.2], padding: [tPad, p.1, p.2]) + bias
    }
}

extension ResnetBlock3D {
    func channelsLast(_ x: MLXArray) -> MLXArray {
        var h = conv1.channelsLast(VAEFastOps.frameNorm(x, norm1, silu: true))
        h = conv2.channelsLast(VAEFastOps.frameNorm(h, norm2, silu: true))
        return h + (convShortcut?.channelsLast(x) ?? x)
    }
}

extension Attention3D {
    func channelsLast(_ x: MLXArray) -> MLXArray {
        let s = x.shape
        let (b, t, hh, ww, c) = (s[0], s[1], s[2], s[3], s[4])
        let h = VAEFastOps.groupNorm(x.reshaped([b * t, hh * ww, c]), groupNorm, silu: false)
        let q = toQ(h).expandedDimensions(axis: 1), k = toK(h).expandedDimensions(axis: 1), v = toV(h).expandedDimensions(axis: 1)
        let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none).squeezed(axis: 1)
        return toOut[0](o).reshaped(s) + x
    }
}

extension Downsample3D {
    func channelsLast(_ x: MLXArray) -> MLXArray {
        conv.channelsLast(MLX.padded(x, widths: [.init((0, 0)), .init((0, 0)), .init((0, 1)), .init((0, 1)), .init((0, 0))]))
    }
}

extension Upsample3D {
    func channelsLast(_ x: MLXArray) -> MLXArray {
        let s = x.shape
        let (b, t, hh, ww, c) = (s[0], s[1], s[2], s[3], s[4])
        // Stock's output channel o = ((i·sf + j)·tf + k)·C + c lands at frame t·tf + k, row h·sf + i, column w·sf + j.
        var h = upscaleConv.channelsLast(x).reshaped([b, t, hh, ww, sf, sf, tf, c]).transposed(0, 1, 6, 2, 4, 3, 5, 7)
        h = h.reshaped([b, t * tf, hh * sf, ww * sf, c])
        if tf > 1 { h = t == 1 ? h[0..., 0..<1] : concatenated([h[0..., 0..<1], h[0..., 2...]], axis: 1) }
        return conv.channelsLast(h)
    }
}

extension MidBlock3D {
    func channelsLast(_ x: MLXArray) -> MLXArray { resnets[1].channelsLast(attentions[0].channelsLast(resnets[0].channelsLast(x))) }
}

extension Encoder3D {
    /// x [B,C,T,H,W] → [B,C',T',H',W'] like `callAsFunction`, channels-last inside.
    func fast(_ x: MLXArray) -> MLXArray {
        var h = convIn.channelsLast(x.transposed(0, 2, 3, 4, 1))
        for block in downBlocks {
            for r in block.resnets { h = r.channelsLast(h) }
            for d in block.downsamplers { h = d.channelsLast(h) }
        }
        h = midBlock.channelsLast(h)
        h = convOut.channelsLast(VAEFastOps.frameNorm(h, convNormOut, silu: true))
        return h.transposed(0, 4, 1, 2, 3)
    }
}

extension Decoder3D {
    func fast(_ z: MLXArray) -> MLXArray {
        var h = convIn.channelsLast(z.transposed(0, 2, 3, 4, 1))
        h = midBlock.channelsLast(h)
        for block in upBlocks {
            for r in block.resnets { h = r.channelsLast(h) }
            for u in block.upsamplers { h = u.channelsLast(h) }
        }
        h = convOut.channelsLast(VAEFastOps.frameNorm(h, convNormOut, silu: true))
        return h.transposed(0, 4, 1, 2, 3)
    }
}

extension SeedVR2VAE {
    /// `encode` on the optimized path (same tiling and blending).
    public func encodeFast(_ xIn: MLXArray, tile: Int? = nil) -> MLXArray {
        let x = xIn.ndim == 4 ? xIn.expandedDimensions(axis: 2) : xIn
        let body: (MLXArray) -> MLXArray = { part in self.encoder.fast(part)[0..., 0..<self.latentChannels] * self.scalingFactor }
        guard let tile else { return body(x) }
        return Self.tiled(x, tile: tile, overlap: 64, up: 1, down: 8, body: body)
    }

    /// `decode` on the optimized path (same tiling and blending).
    public func decodeFast(_ zIn: MLXArray, tile: Int? = nil) -> MLXArray {
        let z = zIn.ndim == 4 ? zIn.expandedDimensions(axis: 2) : zIn
        let body: (MLXArray) -> MLXArray = { part in self.decoder.fast(part / self.scalingFactor) }
        guard let tile else { return body(z) }
        return Self.tiled(z, tile: tile / 8, overlap: 8, up: 8, down: 1, body: body)
    }
}
