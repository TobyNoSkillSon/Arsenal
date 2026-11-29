+++
hypothesis = "Z-Image Turbo runs natively in Swift/MLX on the bundled flux worker in its release precision, BF16, with each component matching an independent reference within BF16 rounding, and its text encoder and VAE stored once for it and NitroFusion 2."
change = "New ZImage library in the flux family (models/flux2-klein-4b/runners/swift/Sources/ZImage): Qwen3-4B prompt encoder (35 layers, hidden_states[-2], on Flux3Klein's Qwen layers), single-stream DiT with 3-axis RoPE and a runtime LoRA branch, FLUX.1 VAE decoder (Flux2Klein's decoder with a 16-channel input), diffusers' shifted flow schedule, pipeline. The flux worker loads it when a folder's architecture is z-image-turbo or nitrofusion2. This folder pins mlx-community's BF16 transformer and two shared assets: FLUX.2 Klein 4B's Qwen3-4B files and Tongyi's VAE."
measurement = "M5 Max, 8 Nov 2026, Mac in use (correctness only; timings below are quick checks). Per-component parity against transformers Qwen3 on MPS in BF16 (text encoder) and mflux 17b47e9a in BF16 (DiT, VAE), schedule against diffusers 0.42.1, source checks by HTTP range reads, FP16 format check, one 1024 x 1024 smoke viewed at 100%."
verdict = "kept"
numbers = { text_encoder_rel_l2 = 0.00334, text_encoder_cosine = 0.999994, dit_t0_rel_l2 = 0.0112, dit_t0_cosine = 0.99994, dit_second_step_rel_l2 = 0.0274, dit_second_step_cosine = 0.99963, dit_second_step_floor = 0.0284, vae_rel_l2 = 0.0247, vae_cosine = 0.99970, vae_floor = 0.0245, bf16_rounding_equal_fraction = 1.0, text_encoder_tensors_equal = 396, smoke_peak_gb_quick_check = 25.9, smoke_seconds_quick_check = 13.6 }
links = ["../README.md", "../gate/gate.toml", "../../nitrofusion2/log/001-port.md"]
+++

Reference code: mflux (MIT) at 17b47e9aa0fd4b65a3ec03b46db31c911e8ac18d, `src/mflux/models/z_image`, and diffusers 0.42.1 `ZImagePipeline` / `ZImageTransformer2DModel` / `FlowMatchEulerDiscreteScheduler` (the maker's pipeline), read for every formula. Python only captured references (`lab/scripts/capture_ref.py`, run once per capture); nothing serves the model in Python.

## Sources

- **Transformer.** Tongyi-MAI/Z-Image-Turbo ships it in float32 (24.6 GB), past this port's download budget and past Arsenal's "no FP32" rule. `mlx-community/Z-Image-Turbo-bf16` at 0855b22d has the same 521 tensor names and shapes in BF16. Check (`lab/scripts/bf16_rounding_check.py`, HTTP range reads): every one of the 521 tensors sampled at its first and last 4,096 elements and three random 4,096-element runs, 6,861,888 elements in all: 100.000000% equal the round-to-nearest-even BF16 of the vendor's float32 value; none is a truncation; no NaN. A sampled check, not a full-file comparison, but every tensor was read.
- **Text encoder.** Tongyi's text_encoder shards 1 and 2 are byte-identical to Qwen/Qwen3-4B's (same LFS SHA-256); shard 3 differs. FLUX.2 Klein 4B's local Qwen3-4B copy (read only) against Tongyi's files (`lab/scripts/te_compare.py`): same 398 names, dtypes and shapes; 217 tensors up to 8 MiB compared in full and 181 larger ones at 8 MiB each (first and last MiB and six random MiB), 1.9 GB compared. 396 tensors equal; the 2 that differ are `model.layers.35.mlp.up_proj.weight` and `down_proj.weight`, the last layer's MLP. Z-Image reads `hidden_states[-2]`, the stream after layer 34, so layer 35 never runs and is never loaded. The tokenizer.json files are byte-identical (SHA-256 aeb13307…). Decision: the shared asset `qwen3-4b-text-encoder` pins Klein's text_encoder and tokenizer files at Klein's revision, so Get links Klein's blobs where Klein is installed and nothing is downloaded twice; NitroFusion 2 declares the same asset.
- **VAE.** Tongyi's vae/ (BF16, 168 MB; the same LFS object as mlx-community's), the shared asset `z-image-vae`.

## Parity (BF16 against BF16)

Fixed inputs: the prompt `A red fox sitting in fresh snow at dawn beside a wooden sign that reads "OPEN", soft golden light, 35mm photo.` (36 tokens); latents normal(key 7) [16, 32, 48] (a 256 x 384 image, non-square so a transposed axis shows); the second step x₁ = noise + (σ₁ − 1)·v₀ from the reference's own first step (σ₁ = 0.954545438, 8 steps); VAE latents normal(key 11) [16, 32, 48]. Run with `scripts/test.sh --heavy --filter ZImageParity` through `scripts/mlock gpulock` and `lab/scripts/heavy.sh`: 5 tests pass.

Weights each check ran on: the text-encoder parity loads FLUX.2 Klein 4B's Qwen3-4B files (`text_encoder/` at e7b7dc27, the files the `qwen3-4b-text-encoder` asset pins, read from the local Arsenal snapshot) on both sides: transformers on MPS and the Swift port. The reference's ids come from Tongyi's own tokenizer and chat template at f332072a, the port's from Klein's tokenizer.json (byte-identical). Tongyi's text-encoder shards were not downloaded; their equality to Klein's copy for every tensor Z-Image runs rests on the range-read comparison above (217 tensors in full, 181 sampled). The DiT checks ran on the pinned transformers (mlx-community 0855b22d, ChenDY 62d1a700), the VAE check on Tongyi's vae/ at f332072a.

| Component | Reference | rel L2 | cosine | bound |
|---|---|---|---|---|
| tokenizer + chat template ids | transformers, Tongyi's tokenizer, `enable_thinking=True` | exact (36 ids; Klein's tokenizer gives the same) | | exact |
| text encoder, layer 0 | transformers Qwen3, MPS BF16 | 0.00278 | 0.999996 | 0.02 |
| text encoder, hidden_states[-2] | transformers Qwen3, MPS BF16 | 0.00334 | 0.999994 | 0.05, cos 0.998 |
| DiT one step, t = 0 (the real first step) | mflux BF16, diffusers timestep order | 0.0112 | 0.99994 | 0.035, cos 0.999 |
| DiT second step, t = 0.0455 (in distribution) | mflux BF16 | 0.0274 | 0.99963 | 0.04 (floor 0.0284) |
| DiT one step, t = 0.3 on pure noise (stress only) | mflux BF16, diffusers timestep order | 0.107 | 0.9943 | finite, cos 0.99 (floor 0.060) |
| VAE decode, 256 x 384 | mflux BF16 (whole image) | 0.0247 | 0.99970 | 0.035 (floor 0.0245) |
| schedule, 1/4/8 steps | diffusers 0.42.1 | within 1 ulp | | 1 ulp |

Bounds are measured BF16 floors of the reference itself, not tuned to pass. VAE: mflux's own two decoders (whole image with BF16 GroupNorm, row strips with float32 GroupNorm) differ by 0.0245 on the same latents (`lab/scripts/vae_floor.py`). DiT (`lab/scripts/dit_probe.py`): mflux against itself with only the timestep MLP's rounding order changed moves by 0.0284 on the second step and by 0.060 at t = 0.3 on pure noise. That last input is off-distribution (pure noise labelled as 70% clean); a one-rounding change moves the reference itself by that much, and the port's distance there changed from 0.077 to 0.107 between the two reference orders, so it is recorded, not used as a pass bound.

Timestep order: diffusers casts the float32 sinusoid to BF16 before the timestep MLP; mflux feeds it in float32 and casts the result. The port follows diffusers (the maker's pipeline). Against mflux in its own order the t = 0 step differs by 0.013 here, and NitroFusion 2's by 0.055 (its log); against mflux in diffusers' order, by 0.011 and 0.027. The references are therefore captured in diffusers' order (`capture_ref.py dit … diffusers`).

## Precision

BF16, the release's precision. FP16 check (`zimage-lab fp16`): one DiT step with FP16 weights and activations on the t = 0 inputs is not finite (NaN), against BF16's rel L2 0.0131 to the reference; the BF16 residual stream reaches 6,944 in magnitude before the attention and feed-forward outputs that mflux reports near 1.4 x 10^5 and 10^6. FP16 fails the format check, so no FP16 copy is offered.

## Schedule

diffusers' ZImagePipeline with guidance 0: sigmas linspace(1, 1/N, N), shifted by 3.0 (the release's scheduler_config, no dynamic shift), then 0; the model's time is (1000 − 1000σ)/1000; Euler steps x += (σ_{i+1} − σ_i)·v on float32 latents, v the negated transformer output. The default is 8 steps. The vendor's README calls the pipeline with `num_inference_steps=9` and notes that this "actually results in 8 DiT forwards": its pipeline at release ended the schedule on σ = 0, a step that changes nothing. In the current diffusers code 9 steps are 9 forwards; 8 steps on 1 − i/8 reproduce the vendor's 8 effective forwards exactly. mflux shifts by image size (μ from the sequence length) instead of the release's fixed 3.0; the port follows the release.

## End-to-end smoke (quick check)

`zimage-lab generate z-image-turbo … 42 8 1024 1024` with the parity prompt, through gpulock, swap unchanged (2.75 GB before and after): load 4.8 s, 20.3 GB active; image 13.6 s, MLX peak 25.9 GB. Viewed at 100% in four 512-pixel tiles and a centred crop of the face: the sign reads "OPEN" in crisp letters on weathered wood with snow on top; the fox's face, eyes, whiskers, ears, four legs and paws are well formed; fur and snow have fine detail; no grid, seam or banding. Uncontrolled timings with the Mac in use, not benchmarks.

## Memory declared for Load admission (quick check)

Same tool, same prompt and seed at 2048 x 2048 (the schema's largest size), through gpulock, swap 2.72 GB before and 2.70 GB after: 20.3 GB resident, MLX peak 42.8 GB, 95 s. Admission is decided at Load, before any request size is known, so the folder declares the 2048 figure, rounded up to 44,000 MB for the process around MLX's arrays, as the BF16 format's `ram_mb` (a forecast basis: it gates Load and Get more models' fit mark, and does not arm the runaway stop). A 1024 x 1024 request needs about 26 GB, so a 32 GB Mac is asked before loading even though 1024 fits. Viewed at 100%, the 2048 image is sharp with no seam or banding, but it shows a detached second fox tail beside the fox, a duplication typical of sizes above training. That is one seed, so 2048 stays allowed, as the vendor's resolution range does.

## Notes for integration

The ZImage code lives in FLUX.2 Klein 4B's runner folder (Workers/Flux links to models/flux2-klein-4b/runners/swift), as FLUX 3 Image Klein's does, so Klein's folder digest and implementation fingerprint change and its recorded evidence may read Stale until integration refreshes it. Edits to existing Klein and FLUX 3 sources are two initializers made public (Flux2Klein `VAEDecoder.init(latentChannels:blockOut:)`, default 32 unchanged; Flux3Klein `Flux3QwenLayer.init`) and the architecture dispatch in FluxWorker/Runner.swift. docs/MODELS.md and the signed catalog are regenerated by the coordinator's catalog build.

## FP16 for the text encoder and VAE (11 Nov 2026)

The FP16 component checks for the text encoder and the VAE were not run (no GPU time was available for this run). The DiT
fails FP16 (above), and until those two checks run, the whole model, text encoder and VAE included, stays BF16.
