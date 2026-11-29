// SPDX-License-Identifier: MIT
// Z-Image's VAE is the FLUX.1 autoencoder (diffusers AutoencoderKL, 16 latent channels, no quant/post-quant convs):
// decode only, NHWC, on Flux2Klein's decoder (the same diffusers decoder layout with a 16-channel conv_in). Latents are
// unscaled as z / 0.3611 + 0.1159 in the VAE's dtype (diffusers casts the float32 latents to the VAE dtype first).
import Flux2Klein
import Foundation
import MLX
import MLXNN

public final class ZImageVAE: Module {
    public static let scaling: Float = 0.3611, shift: Float = 0.1159
    @ModuleInfo public var decoder: VAEDecoder
    public init(blockOut: [Int] = [128, 256, 512, 512]) {
        _decoder.wrappedValue = VAEDecoder(latentChannels: 16, blockOut: blockOut)
    }

    /// Latents [16, H/8, W/8] (float32 state) → image NHWC [1, H, W, 3] in [-1, 1] (unclipped), in `dtype`.
    public func decode(_ latents: MLXArray, dtype: DType) -> MLXArray {
        let z = latents.asType(dtype).transposed(1, 2, 0)[.newAxis]
        let scaled = z / MLXArray(Self.scaling).asType(dtype) + MLXArray(Self.shift).asType(dtype)
        return decoder(scaled)
    }
}
