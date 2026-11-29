<!-- SPDX-License-Identifier: MIT -->
# Z-Image Turbo

Alibaba Tongyi-MAI's distilled image model, on this Mac in Swift and MLX: a 6B single-stream diffusion transformer over Qwen3-4B prompt features and the FLUX.1 autoencoder, 8 steps, no guidance. It makes photographic images and illustrations from a prompt and renders English and Chinese text inside them. The weights are Apache-2.0.

## Operations

- **generate**: `prompt`, `width` and `height` (multiples of 16, 256 to 2048; default 1024 x 1024), `steps` (1 to 50, default 8), `seed`, `n` (1 to 4).

Results are PNG files. The same seed and prompt give the same image. Different seeds of one prompt give similar images; that low variety is a trait of the model.

## Prompts

Describe what the image shows: subjects, setting, style, lighting and camera. Put text to render in quotes. The text encoder reads the first 512 tokens of the prompt.

## Weights

About 21 GB in BF16, the release's precision:

- the transformer, 12.3 GB, from `mlx-community/Z-Image-Turbo-bf16`. Tongyi ships it in float32 (24.6 GB); this copy has the same tensors and every sampled value is the vendor's float32 value rounded to the nearest BF16 (`log/001-port.md`);
- the Qwen3-4B text encoder with its tokenizer, 8 GB, and the VAE, 0.17 GB, as two shared assets. NitroFusion 2 uses the same two, so they are stored once. The text encoder is read from FLUX.2 Klein 4B's copy, which matches Z-Image's in every tensor Z-Image runs; a Mac that has FLUX.2 Klein 4B downloads nothing for it.

## Memory and precision

It runs in BF16. In FP16 one transformer step is already not finite (its attention and feed-forward outputs pass FP16's 65,504), so no FP16 copy is offered. A quick check on an M5 Max (8 Nov 2026, Mac in use, not a benchmark): 20.3 GB loaded, 25.9 GB peak and 13.6 s for one 1024 x 1024 image in 8 steps; 42.8 GB peak at 2048 x 2048. Arsenal asks before loading on a Mac with less than 44 GB free, the 2048 figure.

## Licence

Weights: Apache-2.0 ([model card](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/f332072aa78be7aecdf3ee76d5c247082da564a6/README.md)), commercial use allowed. The text encoder (Qwen3-4B, via FLUX.2 Klein 4B) and the VAE are Apache-2.0.

The Swift code is Arsenal's (MIT), ported from mflux (MIT) and checked against diffusers' `ZImagePipeline`; see `log/001-port.md`.
