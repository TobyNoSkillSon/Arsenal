+++
hypothesis = "Running the DiT blocks' element-wise stages (modulation, q/k RMSNorm + RoPE, SwiGLU, gated residual) as single compiled MLX graphs would shorten each denoising step without changing its numbers."
change = "Flux3FastOps (compiled graphs of the stock expressions) behind ModelPrecision.FastPathSwitch site flux3.transformer; admitted per Mac at Load by FastPathGate (one t2i and one edit velocity on 64 image and 16 text tokens, stock against fast, BF16 tolerance); fallback to stock on any MLX error or non-finite velocity."
measurement = "Controlled: M5 Max 128 GB, 9 Nov 2026 21:30, idle Mac on AC (integrator's idle phase), GPU lock held, flux3-lab fastpath: 1024 x 1024 (4,176 tokens), one warm-up per arm, then stock and fast interleaved, 5 rounds of 4 transformer steps each; full-size velocity parity on the same inputs."
verdict = "kept"
numbers = { median_stock_step_s = 0.874, median_fast_step_s = 0.840, speedup = 1.04, velocity_relative_rms = 0.0, load_check_s = 3.8, peak_gb = 21.2 }
links = ["../README.md", "../../../docs/KERNELS.md"]
+++

Bit-identical to stock on M5 Max (velocity difference exactly zero at 1,024 px and in the load check), 4 % faster per
step, about 0.5 s per 16-step image. The first Load on a Mac pays the 3.8 s check once; the verdict is saved.
