# Video family: provenance

## LTX-2.5 Fast (`Sources/LTXVideo`, served by `VideoWorker.LTXAdapter` for `models/ltx-2.5-fast`)

The model code is **xocialize/ltx-2-mlx-swift** (Apache-2.0, Copyright (c) 2026 Xocialize; licence text
`LICENSE-ltx-2-mlx-swift`), commit `8b9395080d1cd1e70bae89c2fa4ff98f718db3e1`, `Sources/LTX2`. That port mirrors the
MLX Python oracle dgrauet/ltx-2-mlx and gates every component against it (per-op cosine >= 0.999; its `parity/`
goldens are weight-derived and not distributed). Each copied file keeps its upstream text under an SPDX header that says
whether Arsenal changed it.

Taken: the joint audio-video DiT, connector, video VAE encoder and decoder, spatial upsampler, audio VAE, vocoder, the
distilled denoise loop and schedule, positions, keyframe masks, tiling, LoRA and IC plumbing the pipeline file refers
to, the Gemma-4 encoder tap, and `Sources/MLXLTX2/FrameCodec.swift` (now `Sources/VideoWorker/FrameCodec.swift`).

Left out: the DFR, outpaint, retake and audio-to-video pipelines, the Gemma-3 (LTX-2.3) encoder, the prompt enhancer,
the MLXEngine package wrapper and its configuration tiers, and HV2 weight streaming.

Changes for Arsenal:

- Builds on Arsenal's pins (ml-explore/mlx-swift `901941965d82`, mlx-swift-lm `bd4b7434` = 3.31.4) instead of the
  xocialize mlx-swift 0.33 fork and mlx-swift-lm 3.33.
- Gemma-4 text tower: `VendoredGemma4Text.swift` is mlx-swift-lm's `Gemma4Text.swift` at Arsenal's pin (MIT,
  `LICENSE-mlx-swift-lm`) with access widened and generation-only parts removed, so the 49-state tap no longer needs
  upstream's `@_spi(GemmaEncoder)`. `Gemma4Encoder.load` reads the shards, applies the config's affine quantization and
  loads the tokenizer with swift-transformers instead of `#huggingFaceLoadModel`.
- The pipeline refuses LTX-2.3 checkpoints (2.5 only).
- `MLXExactConv` is replaced by `MLX.conv3d` in `VideoVAE.swift`: the default conv route upstream is already plain
  `MLX.conv3d` (implicit GEMM) and the exact-conv route only served its exactness gate; the other call site is the
  1x1x1 shortcut of the PrunaVAED decoder's channel adapter, a decoder this folder does not pin or load.
- `xocialize/mlx-profiling` is replaced by no-op shims (`Shims.swift`); weight streaming by stubs that throw if ever
  constructed (`StreamingStub.swift`; streaming is opt-in upstream and Arsenal never opts in).
- `LTX2Pipeline.residentParameters` added for the worker's parameter inventory.
- The two env-gated debug prints (`LTX_STEP_DELTA`, `LTX_DEBUG`) write to stderr: stdout is the worker's wire.
- FrameCodec writes to the request's output file; profiler notes, the self-test and the engine-actor entry point removed.

Written for Arsenal (MIT): `VideoWorker/LTXAdapter.swift`, `VideoRequest.swift`, `Registry.swift`, `Shims.swift`,
`StreamingStub.swift`.

Weights: Lightricks LTX-2.5, LTX-2.x Community License (not open), pinned in `models/ltx-2.5-fast/model.toml`; never
bundled.
