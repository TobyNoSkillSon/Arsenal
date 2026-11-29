# FLUX.2 Klein 4B Swift runner: provenance

Arsenal code under MIT. Adapted, not vendored as a dependency:

- **xocialize/flux2-klein-swift** (MIT, Copyright (c) 2026 Xocialize), commit `d8a9fa2b5dc6c3c336bf05d504708377ef26d5c4`:
  the MMDiT (`Transformer.swift`) and the Qwen3 tap encoder and chat template (`TextEncoder.swift`). Its Qwen3 code was
  itself adapted from ml-explore/mlx-swift-lm (MIT). Licence text: `LICENSE-flux2-klein-swift`.
- Written for Arsenal from the vendor's diffusers implementation (Apache-2.0) as the specification: the VAE decoder, the
  scheduler and pipeline, weight loading, PNG helper and the ArsenalWire runner.

Weights: Black Forest Labs FLUX.2 Klein 4B, Apache-2.0, pinned in `model.toml`.

# FLUX 3 Image Klein Swift runner (`Sources/Flux3Klein`, served by FluxWorker for the add-on folder)

Arsenal code under MIT, ported op for op from **mflux** (MIT, Copyright (c) 2026 Filip Strand), commit
`9669af51ff643f1d6d109a29e24f43e61daeb2f1`: `src/mflux/models/flux3` (transformer, flow-map scheduler, prompt encoder,
latent creator, reference images), the shared Qwen3-VL text tower (`models/common_models/qwen3_vl`,
`models/flux2/model/flux2_text_encoder`) and the FLUX.2 VAE encoder (`models/flux2/model/flux2_vae/encoder`). Licence
text: `LICENSE-mflux`. The VAE decoder is FLUX.2 Klein's (`Sources/Flux2Klein/VAE.swift`). The LANCZOS resample is a
reimplementation of Pillow's algorithm (no Pillow code). mflux is the parity reference, not a dependency.

Weights: Black Forest Labs FLUX 3 Image Klein, FLUX Kommunity License v1.0 (not open; text encoder Apache-2.0); a signed
catalog model (`models/flux3-image-klein`) whose weights the user downloads from Hugging Face after accepting the licence there, never bundled.

# Z-Image Turbo and NitroFusion 2 Swift runner (`Sources/ZImage`, served by FluxWorker for both folders)

Arsenal code under MIT, ported from **mflux** (MIT, Copyright (c) 2026 Filip Strand), commit
`17b47e9aa0fd4b65a3ec03b46db31c911e8ac18d`: `src/mflux/models/z_image` (transformer, text encoder, VAE, latent creator),
with diffusers' `ZImagePipeline`, `ZImageTransformer2DModel` and `FlowMatchEulerDiscreteScheduler` (Apache-2.0) as the
specification for the schedule, positions and dtypes. Licence text: `LICENSE-mflux`. The Qwen3 layers are FLUX 3's
(`Sources/Flux3Klein/TextEncoder.swift`), the VAE decoder FLUX.2 Klein's (`Sources/Flux2Klein/VAE.swift`, 16-channel
input). NitroFusion 2's step shifts and LoRA scales follow its maker's `inference.py` (Apache-2.0). mflux, transformers
and diffusers are parity references, not dependencies.

Weights: Tongyi-MAI Z-Image Turbo (mlx-community's BF16 copy of the transformer) and ChenDY/NitroFusion2, both
Apache-2.0, pinned in `models/z-image-turbo/model.toml` and `models/nitrofusion2/model.toml`; the shared Qwen3-4B text
encoder (FLUX.2 Klein 4B's files) and VAE (Tongyi's) are Apache-2.0.
