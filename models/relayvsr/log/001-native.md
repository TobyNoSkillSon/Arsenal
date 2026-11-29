+++
hypothesis = "RelayVSR runs in the restoration worker as Arsenal's own MLX-Swift port of the makers' code, at FP16 from the BF16/FP32 release."
change = "RelayVSRNative ports Wan2.2-TI2V-5B's streaming one-step keyframe model, the Flash decoder and the relay stream; RelayVSRAdapter streams a clip through it with one seed and keeps the source audio; Get casts both files to FP16."
measurement = "RelayVSRTests.componentsMatchMakerReference at FP16 against the makers' PyTorch code on MPS at BF16, on its own saved inputs and noise (192 × 352 crop of the makers' demo clip): Wan constants rel L2 ≤ 0.0035; Wan LQ projector 0.0021, block 0 0.0026, last block ≤ 0.0121; Wan prediction over six keyframes 0.0106–0.0125 (cosine ≥ 0.99992); Wan latent 0.0165–0.0235 (cosine ≥ 0.99972); Flash decoder on the makers' latents 0.0040–0.0054; relay stream end to end 0.0073 (cosine 0.99997); all finite. Bounds fixed before the run: rel L2 ≤ 0.05, cosine ≥ 0.999."
verdict = "kept"
numbers = { wan_pred_rel_l2_max = 0.0125, wan_latent_rel_l2_max = 0.0235, flash_rgb_rel_l2_max = 0.0054, end_to_end_rel_l2 = 0.0073 }
links = ["../README.md", "../gate/parity-fp16.json", "../../../Workers/Restoration/PORTED-FROM.md"]
+++

FP16 is selected: every component passes against the makers' BF16 code, so no BF16 run of the port was needed.

## Reference

The makers' code at `kopperx/RelayVSR@e856773`, run unmodified on MPS at BF16 (torch 2.15.0, diffusers 0.37.1 in a uv
venv under `lab/`) with three portable substitutions, none numerical:

- `triton` is stubbed only while `models/wan/spatial_attention.py` imports (its kernel is CUDA-only and never runs).
- Wan's streaming spatial window off CUDA goes through FlexAttention's `create_block_mask(spec.mask_mod())`; the capture
  evaluates the same `mask_mod` densely and runs SDPA under that boolean mask.
- Flash's local attention takes the makers' own chunked-SDPA reference path (backend `auto` off CUDA).

Inputs: the first 76 frames of `assets/demo/input.mp4` (624 × 360, 16 fps), cropped to rows 84–276 and columns
136–488 (192 × 352), so Wan's token grid is 24 × 44 and both sides of its 22 × 40 window bite, and Flash's token grid is
48 × 88 under its 24 and 48 windows. Captured once:

- Wan: a streaming state run over six keyframes (source frames 0, 15, …, 75, seed 42 on the MPS generator), each
  keyframe's 4× bilinear input, noise, LQ-projector tokens, block 0 and block 29 outputs, prediction and latent, and
  the conditioning cache (time embedding, timestep projection, projected prompt).
- Stream: `CollaborativeFrameStream` on the first 31 frames with window 16 (keyframes 0, 15, 30), its keyframe noise
  and latents, every output frame, and the first LR-encoder output.

The port then runs each component on the reference's own inputs: Wan keyframe by keyframe through one state (so the
four-slot K/V ring wraps at keyframes 4 and 5), Flash on the reference's latents with the same windows, and the whole
`RelayVSRStream` on the reference's noise. Peak MPS memory of the reference was 15.1 GB; swap did not grow.

A Flash-only capture with fixed random latents (seed 1234) gave the same picture before the Wan file had downloaded:
LR encoder 0.0046, window 0 0.0076, window 1 0.0053, shared keyframe frame 0.0071.

## Results (FP16 port against the BF16 reference)

| Component | rel L2 | cosine |
|---|---|---|
| Wan time embedding | 0.0035 | 0.999994 |
| Wan timestep projection | 0.0021 | 0.999998 |
| Wan projected prompt | 0.0030 | 0.999995 |
| Wan LQ projector, keyframes 0 / 5 | 0.0020 / 0.0021 | 0.999998 |
| Wan block 0, keyframes 0 / 5 | 0.0026 / 0.0026 | 0.999996 / 0.999997 |
| Wan block 29, keyframes 0 / 5 | 0.0121 / 0.0096 | 0.999926 / 0.999954 |
| Wan prediction, keyframes 0–5 | 0.0125, 0.0121, 0.0113, 0.0109, 0.0107, 0.0106 | ≥ 0.999923 |
| Wan latent, keyframes 0–5 | 0.0235, 0.0216, 0.0187, 0.0174, 0.0166, 0.0165 | ≥ 0.999725 |
| Flash LR encoder, frame 0 | 0.0046 | 0.999989 |
| Flash RGB, window 0 (frames 0–15) | 0.0054 | 0.999986 |
| Flash RGB, window 1 (frames 16–30) | 0.0050 | 0.999988 |
| Flash RGB, frame 15 (shared keyframe) | 0.0040 | 0.999992 |
| Relay stream end to end, 31 frames | 0.0073 | 0.999974 |

The latent is noise minus prediction from σ = 1, and the two partly cancel, so its relative error is about twice the
prediction's. Numbers are from one run on an M5 Max (8 Nov 2026); they are correctness checks, not benchmarks.

## End-to-end smoke (quick check)

`RelayVSRTests.smokeUpscalesAClip`: the adapter as the worker runs it (FP16 load from the pinned snapshot,
`upscale_video` with defaults) on the first 32 frames of the makers' demo clip, 624 × 360 at 16 fps, through gpulock on
8 Nov 2026. Result: one H.264 MP4, 2496 × 1440, 32 frames for 32, timestamps from zero; the whole test took 65 s
including the 10 GB load (not a benchmark: the Mac was in use). Swap did not grow.

Looked at frames 0, 7, 15, 16 and 31 at 100% beside a 4× bicubic of the source (centre, top-left and bottom-right
768 × 512 crops). Detail rises over bicubic where the source has it (denim weave and seams, separated fingers, building
windows); motion blur stays blur; frame edges, tile borders and the window boundary (frames 15 → 16) show no seams,
and frame-to-frame change follows the source's (24.2 vs 22.1 mean absolute change at 15 → 16, the same ratio as
elsewhere), so no keyframe flicker. In the blurred foliage of frame 31 it invents crisp leaf texture with a few hard
dark and white specks where the source has soft highlights: the generative behaviour the card's limits describe.

## FP16 headroom and failure handling (8 Nov, after review)

The smoke test now records the largest absolute value the Wan residual stream reaches, taken in float32 before each
cast back to FP16, after every self-attention, cross-attention and feed-forward update of all 30 blocks, over the
clip's three keyframes: **856** (measured; same 32-frame 624 × 360 clip, FP16 load, one gpulock run, swap flat). That is
1.3% of FP16's 65504 and far under the 20,000 line set for moving the residual stream to float32, so it stays FP16.
MLX's peak allocation over the load and the run was 23.0 GB (quick check, not a benchmark).

The stream checks every keyframe latent and every decoded frame for non-finite values and fails the job with
`invalid_model_output` and a plain message instead of writing garbage (`nonFiniteLatentStopsTheStream`,
`nonFiniteRefusalBecomesAJobFailure`). The host's cancellation is checked before every keyframe and every frame
decode inside a window (`cancellationStopsInsideAWindow`: a cancel at the third decode of a 16-frame window stops
there).

## Weak or not covered

- One fixed crop of one clip; resolutions where the Wan window does not bite on either side use plain attention and
  were checked only by the window-mask unit test.
- The keyframe noise in Arsenal comes from MLX's generator, not torch's MPS generator, so an Arsenal run is not
  bit-for-bit the makers' run for the same seed; the parity runs feed the makers' noise.
- Below four times, Arsenal first reduces the source with PIL bicubic; the makers' code has no such path.
- No speed or memory benchmark was run (the Mac was in use).
