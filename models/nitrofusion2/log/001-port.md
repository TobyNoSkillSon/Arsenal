+++
hypothesis = "NitroFusion 2 runs on Z-Image Turbo's Swift/MLX port by swapping the transformer and following its maker's schedule and LoRA recipe, matching mflux within BF16 rounding, with no second copy of the text encoder or VAE."
change = "Folder for ChenDY/NitroFusion2 at 62d1a700 (architecture nitrofusion2) on the ZImage library: its BF16 diffusers transformer and the rank-64 de-distillation LoRA (270 Linears, applied as a runtime branch whose scale changes per step); the shared assets qwen3-4b-text-encoder and z-image-vae, declared exactly as in models/z-image-turbo. Schedule and LoRA scales from the maker's inference.py: shift 3/6/8/9 for 1/2/3/4 steps on sigmas 1 − i/N, LoRA 0.5 on the first of two steps (0.5, 0.6, 0.7 on early steps of three or four), off on the last; no guidance."
measurement = "M5 Max, 8 Nov 2026, Mac in use (correctness only; timings are quick checks). DiT steps against mflux 17b47e9a in BF16 with and without the LoRA (merged into the weights on the reference side), schedule against diffusers 0.42.1, one 1024 x 1024 two-step smoke viewed at 100%. Shared components in models/z-image-turbo/log/001-port.md."
verdict = "kept"
numbers = { dit_t0_rel_l2 = 0.0265, dit_t0_cosine = 0.99965, dit_lora_t0_rel_l2 = 0.0293, dit_lora_t0_cosine = 0.99958, dit_second_step_rel_l2 = 0.0291, dit_second_step_cosine = 0.99958, dit_second_step_floor = 0.0275, smoke_peak_gb_quick_check = 26.3, smoke_seconds_quick_check = 4.1 }
links = ["../README.md", "../gate/gate.toml", "../../z-image-turbo/log/001-port.md"]
+++

The transformer has the same 521 tensor names and shapes as Z-Image Turbo's (the same index file), so the port, loader and strict key check are shared. The LoRA file has 540 BF16 tensors, `transformer.<diffusers path>.lora_A.weight` [64, in] and `lora_B.weight` [out, 64], with no alpha, so PEFT's scaling is the adapter weight alone: y = W·x + s·B·(A·x). The port keeps A and B outside the parameter tree and adds the branch only while s ≠ 0. The reference merges W + s·B·A into the weights instead (all 270 adapters), so the two sides compute the adapter differently.

Same fixed inputs as Z-Image Turbo's log. The second step is the recipe's own: x₁ = noise + (σ₁ − 1)·v₀ with v₀ the reference's LoRA-0.5 first step and σ₁ = 0.857142866 (shift 6), then the plain model at t = 0.142857. References in diffusers' timestep order (see Turbo's log); 5 heavy tests pass.

| Component | Reference | rel L2 | cosine | bound |
|---|---|---|---|---|
| DiT one step, t = 0 (the real first step) | mflux BF16 | 0.0265 | 0.99965 | 0.035, cos 0.999 |
| DiT + LoRA 0.5, t = 0 (the recipe's step 1) | mflux BF16, LoRA merged | 0.0293 | 0.99958 | 0.035, cos 0.999 |
| DiT second step, t = 0.1429 (the recipe's step 2) | mflux BF16 | 0.0291 | 0.99958 | 0.04 (floor 0.0275) |
| DiT one step, t = 0.3 on pure noise (stress only) | mflux BF16 | 0.0598 | 0.99821 | finite, cos 0.99 (floor 0.183) |
| DiT + LoRA 0.5, t = 0.3 on pure noise (stress only) | mflux BF16, LoRA merged | 0.135 | 0.99087 | finite, cos 0.99 |
| schedule, 1 to 4 steps | diffusers 0.42.1 | within 1 ulp | | 1 ulp |

Against mflux in its own timestep order (the float32 sinusoid into the MLP) the t = 0 steps differ by 0.055 and 0.046; in diffusers' order, which the port implements, by 0.027 and 0.029. The t = 0.3 pure-noise point is off-distribution: the reference itself moves by 0.183 there under a single rounding change, so it is recorded, not a pass bound.

Precision: BF16 for the same reason as Turbo (its FP16 step is not finite; Turbo's log).

## End-to-end smoke (quick check)

`zimage-lab generate nitrofusion2 … 42 2 1024 1024` with the same prompt, through gpulock, swap unchanged: load 4.3 s, 20.6 GB active; two steps (LoRA 0.5, then off) in 4.1 s, MLX peak 26.3 GB. Viewed at 100% in four tiles and a face crop: the sign reads "OPEN" in clean white letters on a weathered board; a low sun at dawn behind the trees; the fox's face, eyes, whiskers, ears, legs, paws and tail are well formed; a light film-like grain; no grid, seam or banding. The paper's quality figures (README) are the maker's, not measured here.

## Memory declared for Load admission (quick check)

At 2048 x 2048 (the schema's largest size), same prompt and seed, through gpulock, swap unchanged: 20.6 GB resident, MLX peak 43.1 GB. The folder declares 44,000 MB as the BF16 format's `ram_mb` (forecast basis; reasons in Z-Image Turbo's log). Viewed at 100%: sharp fur, eyes and whiskers, no seam or banding; the sign reads "OPEN" with one letter partly darkened.
