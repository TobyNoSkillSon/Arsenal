+++
hypothesis = "The offline isolator runs several times faster than the straight float32 port on the M5 Max without leaving the parity tolerance frozen before the candidates ran."
change = "FP16 weights and compute with a float32 tail in each Mamba (out_proj to its LayerNorm); band encoders and decoder heads as batched matmuls over runs of equal-width bands; the seven blocks as one compiled MLX graph; one 8 s window per call."
measurement = "Lab build of the shipped sources (lab/voice-isolator/swift), M5 Max 128 GB, 40-core GPU, on AC, macOS 27, 2026-11-20 04:00-05:00 CET, Mac otherwise idle; the night's other lanes took turns through one GPU lock, so no other GPU job ran during a reading (CPU builds of other lanes could run). isolate() on a 60 s 48 kHz clip (9 windows), warm-up first, best of 3; peak memory = MLX peak and the process's peak physical footprint (/usr/bin/time -l). Parity: the 7 reference clips of log/001-port.md after every change."
verdict = "kept"
numbers = { exact_fp32_x_realtime = 9.03, default_x_realtime = 21.02, exact_fp32_footprint_gb = 4.25, default_footprint_gb = 3.16, default_final_rel_l2_max = 4.3e-04 }
links = ["001-port.md"]
+++
# 002 Speed on the M5 Max (2026-11-20)

Tolerance, frozen before any candidate ran: on every reference clip the final audio's relative L2 against the maker's
CPU float32 output ≤ 3e-3 (error at least 50 dB below the voice), cosine ≥ 0.99999, all finite. The 10 ms clip's
output is near silence (max 2.4e-4), so relative figures there say nothing; its absolute error is reported instead.

One change at a time, each parity-checked (60 s clip, best of 3):

| step | × real time | 60 s takes | peak MLX / footprint | worst final rel L2 | verdict |
|---|---|---|---|---|---|
| A exact float32 (TF32 off), plain | 9.03 | 6.65 s | 3.56 / 4.25 GB | 3.3e-5 | baseline |
| B float32 with MLX's TF32 | 9.74 | 6.16 s | 3.56 / 4.26 GB | 1.26e-3 | passes |
| C + batched band encoders/heads | 10.09 | 5.95 s | 3.62 / 4.30 GB | 1.26e-3 | kept |
| D + 4 windows per call | 7.57 | 7.92 s | 9.83 / 9.81 GB | 1.25e-3 | rejected |
| E + 9 windows per call | 7.61 | 7.89 s | 21.7 / 20.0 GB | 1.25e-3 | rejected |
| H C + compiled blocks | 11.59 | 5.18 s | 3.62 / 4.05 GB | 1.26e-3 | kept |
| F FP16, 4 windows | 10.16 | 5.90 s | 7.67 / 6.68 GB | NaN | rejected: overflow |
| I FP16 + float32 Mamba tail, 1 window | 15.91 | 3.77 s | 2.35 / 3.19 GB | 4.4e-4 | kept |
| J I + compiled blocks | 19.68 | 3.05 s | 2.35 / 3.19 GB | 4.4e-4 | **default** |
| K BF16 + compiled | 20.23 | 2.96 s | 2.23 / 2.89 GB | 3.56e-3 | rejected: misses the gate on the music clip |
| L J + native exp2 in the scan | 19.38 | 3.10 s | 2.35 / 3.48 GB | 4.5e-4 | rejected: no gain |
| M exact float32 + batched + compiled | 10.89 | 5.51 s | 3.62 / 4.45 GB | 3.3e-5 | the exact reference path |

Findings:

- MLX runs float32 matmul and attention in TF32 on the M5 by default (`MLX_ENABLE_TF32`); it costs 8 % to turn off and
  is what makes "float32" inexact.
- FP16 overflows inside the Mamba blocks: on the 20 s music clip the scan output reaches 2.3e5 and out_proj's result
  5.4e4 (FP16's limit is 65,504). Keeping out_proj, the residuals, output_proj and the LayerNorm of each bidirectional
  Mamba in float32 fixes it, and the FP16 path is then closer to the reference (rel 2.4e-4 to 4.4e-4) than TF32 float32.
- The scan kernel is 2 ms of a 633 ms window (float32): the cost is the projections and the memory-bound elementwise
  work around them. A window at FP16: attention blocks 21-29 ms each, Mamba blocks 85-90 ms each (before compile).
- Several windows per call is slower and multiplies memory: the per-window graphs are already large enough to fill the
  GPU.

| N J + both directions' in_proj as one matmul, reversed conv and scan instead of flips | 18.68 | 3.21 s | 2.44 / 3.57 GB | 4.3e-4 (bit-identical to J) | rejected: slower |

After a fresh review (same night): the band encoders' LayerNorm moved to float32 (a spectrum bin reaches about 1,000
times the input's peak, so a loud float file would overflow FP16 there), the crossfade weights are computed instead of
stored, files are decoded in 10 s blocks, NaN input is refused, and only full windows use the compiled graph.

The shipped default as committed, measured as Arsenal runs it (the FP16 file made by the kit's own convert, 128 MB;
default settings, no environment variables), about 06:00 CET: 60 s clip 2.86 s best of 5 (3.07, 2.98, 2.86, 2.94,
2.94), **21.0× real time** (RTF 0.048), MLX peak 2.34 GB, peak footprint 3.16 GB; 600 s clip 28.6 s, 21.0× real time,
footprint 3.36 GB. Parity of that path on the 7 clips: final relative L2 2.4e-4 to 4.3e-4, max abs 1.3e-4 to 4.4e-4,
cosine at least 0.9999998; the 10 ms clip 1.3e-4 absolute. Exact mode on the same build (float32, TF32 off, no
compile, plain bands): 4.9e-7, 5.5e-7 and 9.3e-6 relative on the 3 s, 11 s and 20 s clips. Before: the straight float32
port, 9.0× real time and 4.25 GB.

Not tried (next levers): a custom fused depthwise-conv + SiLU + x_proj kernel; int8. Speed was not measured on other chips.
