+++
hypothesis = "Arsenal's native chat worker (mlx-swift-lm Llama) serves SpeakLeash's MLX 8-bit Bielik release with the same teacher-forced logits as an independent implementation, within the BF16 noise of the reference itself."
change = "Admitted Bielik 11B v3.0's exact Llama dimensions in ChatConfiguration; pinned the vendor int8 snapshot; loaded it unchanged (no upconversion)."
measurement = "2026-11-08 Apple M5 Max, debug combined native worker, measurement_logits (prefix forward, then one token at a time) vs Python mlx-lm 0.32.2 / MLX 0.32.4 on the same int8 files, same incremental schedule; 3 Polish fixtures x 32 steps; logits read in their native bf16. Bounds frozen in lab parity.py before the run: per step relative L2 <= 2^-7, cosine >= 0.9999, same top-1 where the reference margin exceeds 2^-7 of the top-1 logit. Post-hoc floor: mlx-lm token-by-token vs mlx-lm one batched pass. Quick check, scripts/mlock gpulock, swap flat."
verdict = "kept"
numbers = { steps = 96, frozen_bound_passed = 73, top1_agree = 95, top1_tie_in_reference = 1, centered_rel_l2_mean_max = 0.0114, floor_centered_rel_l2_mean_max = 0.0106, kl_max = 0.0310, floor_kl_max = 0.0311, load_s = 0.55, downloaded_bytes = 11871526206 }
links = ["../model.toml", "../../../Workers/Chat/Sources/ChatContract/BielikConfiguration.swift", "../../../Workers/Chat/Sources/ChatEngine/ChatMeasurementProbe.swift"]
+++

<!-- SPDX-License-Identifier: MIT -->

The first run failed for a fixture reason: two continuations began with a bare space, which swift-transformers
encodes as one extra token where Hugging Face tokenizers merges it into the next word; teacher forcing then fed
different tokens. Ordinary texts tokenize to identical counts (a 326-word CV, the judge prompt, and a full ChatML
chat: 1,040, 574 and 1,051 tokens in both). The fixtures were rewritten without a leading space and run again.

Second run: the frozen per-step bound held on 73 of 96 steps. Every top-1 token agreed except one step where the
reference itself has an exact tie (80.0 vs 80.0). The failures come from the bound, not the port: end-to-end logits
through 50 layers drift by a common offset of a few tenths, and steps whose logits are centred near zero inflate the
uncentred relative L2. Shift-invariant, the Swift worker's distance to mlx-lm (centred relative L2 mean 0.0044 to
0.0114, KL at most 0.031) equals mlx-lm's distance to itself across kernel paths (0.0103 to 0.0106, KL 0.031). Parity
holds at the reference's own BF16 noise floor; by the strict bound frozen beforehand it does not, and that is recorded.

The reference is a different implementation of the same weights on the same MLX kernels, not the maker's PyTorch
code; the gated 16-bit release was not downloaded, so no 8-bit-versus-16-bit quality comparison exists here.
Raw captures stay in ignored lab/ (private).
