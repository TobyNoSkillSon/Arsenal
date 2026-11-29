<!-- SPDX-License-Identifier: MIT -->
# NitroFusion 2

Z-Image Turbo distilled to one or two steps by Dar-Yen Chen and Yi-Zhe Song, on this Mac in Swift and MLX. It replaces Turbo's 6B transformer and keeps its Qwen3-4B text encoder and FLUX.1 autoencoder, so an image takes 1 or 2 transformer passes instead of 8. The weights are Apache-2.0.

## Operations

- **generate**: `prompt`, `width` and `height` (multiples of 16, 256 to 2048; default 1024 x 1024), `steps` (1 to 4, default 2), `seed`, `n` (1 to 4).

Results are PNG files. The same seed and prompt give the same image.

Steps follow the maker's `inference.py`: flow shift 3 at one step, 6 at two (8 and 9 at three and four). At two or more steps the maker's de-distillation LoRA runs at 0.5 on the first step (0.5, 0.6, 0.7 on the early steps of three or four) and is off on the last, which the maker recommends against artefacts.

## How it compares

From the paper (arXiv 2611.05648, Tables 1 and 2), not measured here. At two steps it matches Z-Image Turbo's eight on composition (GenEval 74.5 against 75.0; DPG 86.2 against 84.9) and is weaker at long text (LongText-EN 76 against 92). At one step, LongText-EN falls to 43.

## Weights

About 21 GB in BF16, the release's precision: its transformer (12.3 GB) and LoRA (0.38 GB) from `ChenDY/NitroFusion2`, plus the Qwen3-4B text encoder (8 GB) and VAE (0.17 GB) that Z-Image Turbo uses. Those two are shared assets, stored once for both models; the text encoder is FLUX.2 Klein 4B's copy, so a Mac that has it downloads nothing for it.

## Memory and precision

It runs in BF16 for the same reason as Z-Image Turbo: its transformer's activations overflow FP16. A quick check on an M5 Max (8 Nov 2026, Mac in use, not a benchmark): 20.6 GB loaded, 26.3 GB peak and 4.1 s for one 1024 x 1024 image in 2 steps; 43.1 GB peak at 2048 x 2048. Arsenal asks before loading on a Mac with less than 44 GB free, the 2048 figure.

## Licence

Weights: [Apache-2.0](https://huggingface.co/ChenDY/NitroFusion2/blob/62d1a7000af9c46a0c4348d936bd7670ff33c1b9/LICENSE), commercial use allowed; the text encoder and VAE are Apache-2.0.

The Swift code is Arsenal's (MIT), shared with Z-Image Turbo; see `models/z-image-turbo/log/001-port.md` and this folder's `log/001-port.md`.
