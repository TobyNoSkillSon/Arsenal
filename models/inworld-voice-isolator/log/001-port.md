+++
hypothesis = "A Swift MLX port of the maker's offline VoiceIsolatorNetwork reproduces the maker's PyTorch outputs to float32 rounding."
change = "Workers/Kit/Sources/KitInworldVoiceIsolator (VoiceIsolator.swift, Model.swift): STFT/iSTFT, 46 band encoders, 4 dual-path attention and 3 dual-path bidirectional Mamba blocks, per-band complex-mask heads, the maker's 8 s / 2 s window placement; the maker's Metal selective-scan kernel through MLXFast.metalKernel."
measurement = "Reference: inworld-voice-isolation 1.0.0 (github.com/inworld-ai/voice-isolator @ c73b3fa), unchanged, PyTorch 2.15.0 CPU float32, on the pinned denoiser.safetensors (sha256 647335a6…). Port: lab build of the same Swift files on mlx-swift 9019419, M5 Max, 2026-11-20 02:55-03:10 CET, Mac otherwise running other night lanes (correctness only, no timing). Seven clips: 3 s and 11 s LibriSpeech with hiss (the maker's own fixtures), 6 s speech + pink noise, 12 s speech + second voice, 20 s speech + music, 1 s, 10 ms."
verdict = "kept"
numbers = { fp32_final_max_abs = 4.8e-05, fp32_final_rel_l2_max = 3.3e-05, fp32_single_window_max_abs = 4.2e-07, tf32_final_max_abs = 9.6e-04, tf32_final_rel_l2_max = 1.26e-03 }
links = ["../gate/header-keys.json"]
+++
# 001 Port and parity with the maker's PyTorch code (2026-11-20)

The maker's package first reproduced its own golden fixtures (rendered by Inworld's independent training-side
reference) on CPU: `tests/inworld/voice_isolation/test_golden.py -k offline`, 6 passed at the maker's 1e-4 tolerance.
That package, unchanged, is the reference below.

Method: the reference dumps every stage for one window (STFT real and imaginary, band tokens, the output of each of the
seven blocks, the decoder's raw 4-channel output per bin, the voice) and the whole windowed render for clips longer than
one window. The port is compared twice: chained (each stage from the port's own previous stage) and teacher-forced (each
stage from the reference's previous stage). Max abs error, relative L2 and cosine per stage.

MLX computes float32 matmul and attention in TF32 on the M5 by default (`MLX_ENABLE_TF32=1`, mlx `utils.h`), which
looked like a bug at first (7e-4 relative error already at the first Linear). With TF32 off the port is exact:

| clip | final audio max abs | final rel L2 |
|---|---|---|
| LibriSpeech 3 s + hiss | 3.0e-7 | 4.9e-7 |
| speech + pink noise 6 s | 4.2e-7 | 5.2e-7 |
| 1 s | 3.0e-7 | 4.3e-7 |
| 10 ms (zero-padded STFT path) | 3.0e-7 | 1.1e-3 of a near-silent output |
| LibriSpeech 11 s + hiss (2 windows) | 4.2e-7 | 5.5e-7 |
| speech + second voice 12 s (2 windows) | 4.8e-5 | 3.3e-5 |
| speech + music 20 s (3 windows) | 9.1e-6 | 9.3e-6 |

Per stage, chained, 3 s clip, TF32 off: STFT 3.5e-7 relative, band tokens 8.4e-7, blocks 0-6 1.2e-6 to 1.8e-6, raw
decoder output 6.4e-7; teacher-forced every stage 1.7e-7 to 9.6e-7. Block 6 carries values up to 7,520 (max abs error
0.07 there, relative 9e-7). The 10 ms clip's voice is near silence (max 2.4e-4), so its relative figure is not
meaningful; its absolute error equals the other clips'.

With TF32 on (MLX's default float32): final audio max abs 3.7e-4 to 9.6e-4, relative L2 4.9e-4 to 1.26e-3, cosine
at least 0.9999993; the error enters at the first matmul and stays at that level through the network.

The batched form of the band encoders and decoder heads (one matmul per run of equal-width bands, 10 runs) gives the
same results: 3 s clip final max abs 3.6e-7, 11 s 4.2e-7 (TF32 off).

Kept as Arsenal's suite: `Workers/Kit/Tests/KitInworldVoiceIsolatorTests` (header keys and shapes, band edges, window
crossfades, refusal of streaming checkpoints; opt-in `.heavy` parity on a 1 s LibriSpeech fixture with every stage at 64
fixed positions and the whole output, from the same reference). Reference dumps and scripts: lab only
(`lab/voice-isolator/refdump.py`, `swift/Sources/Lab/main.swift parity`).

Not checked: resampled input against torchaudio's Kaiser resampler (Arsenal resamples with Core Audio); multi-channel
input against the maker's `to_mono` beyond averaging; the streaming checkpoint (not ported).
