+++
hypothesis = "SeedVR2 spends time on work that does not change its numbers: per-window attention calls, RoPE tables rebuilt in every block, and channels-first VAE activations transposed around every convolution and group norm."
change = "Two FastPathSwitch sites admitted per Mac at Load by FastPathGate: seedvr2.transformer (RoPE cos/sin tables built once per window layout and shared by the blocks; equal-size windows in one batched SDPA call) and seedvr2.vae (channels-last VAE end to end, calling stock's own convolutions and float32 group norms). Fallback to stock on any MLX error or non-finite output."
measurement = "Controlled: M5 Max 128 GB, 9 Nov 2026 21:31-21:35, idle Mac on AC (integrator's idle phase), GPU lock held. upscale_image through the native worker over the wire (isolated support dir), 1280 x 1024 test image at scale 2 (2560 x 2048 output), seed 7. One process per arm, stock and fast interleaved over two rounds; each process one warm-up and one timed request."
verdict = "kept"
numbers = { stock_timed_s = [37.12, 33.16], fast_timed_s = [29.51, 29.59], speedup_mean = 1.19, stock_encode_s = [10.5, 9.5], fast_encode_s = [8.5, 8.6], stock_transformer_s = [4.3, 4.1], fast_transformer_s = [3.7, 3.7], stock_decode_s = [22.2, 19.5], fast_decode_s = [17.3, 17.3], stock_mlx_peak_gb = 44.1, fast_mlx_peak_gb = 40.1, output_sha256_identical = true }
links = ["../README.md", "../../../docs/KERNELS.md"]
+++

Output PNGs are byte-identical to stock (same SHA-256 in every request). A request is about 19 % faster and MLX peak
memory falls by 4 GB, mostly from the VAE no longer materialising transposed copies. A variant that computed group-norm
statistics in place was slower and not exact (relative RMS 2.5e-3), so it was dropped. Video chunks (several frames)
use the same code and are covered by the heavy tests, not by this benchmark.
