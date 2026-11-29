+++
hypothesis = "SpeakLeash's DFlash drafter speeds up greedy decoding of the int8 target without changing a single output token."
change = "DFlash speculative decoding in Workers/Chat (ChatEngine/DFlash): target hidden states at layers 1, 12, 23, 34, 45 feed the 5-layer drafter, a 16-token block is drafted in one pass and verified in one target pass; the longest greedy-matching prefix plus the bonus token is kept. Exact mode verifies each row with the single-row kernels plain decode uses. Ported from z-lab/dflash's MLX backend (MIT); see Workers/Chat/PORTED-FROM.md."
measurement = "2026-11-08 Apple M5 Max (128 GB, AC power, owner away), correctness: scripts/test.sh --heavy --filter DFlashHeavyTests under gpulock, 3 short Polish prompts plus one past 1,024 tokens, 64 tokens each. Speed: release native worker, Workers/Chat/scripts/bench-dflash.py under scripts/mlock measure at 08:36, 5 Polish prompts x 256 tokens, one warm-up per worker and prompt, then A B B A (plain, DFlash exact width 16), 10 samples per arm; the fast arm did not start inside the 400 s budget. Other agents' background processes were running; swap flat at 2,751 MB."
verdict = "rejected"
numbers = { plain_tokens_per_s_median = 43.7, dflash_exact16_tokens_per_s_median = 14.5, dflash_mean_tokens_per_verify = 4.23, plain_peak_mb = 11991, dflash_peak_mb = 14387, identical_text = 5, prompts = 4, exact_mode_divergences = 0, fast_mode_first_divergence_token = 52, fast_mode_divergence_margin = 0.0, mean_tokens_per_verify_width16 = 5.3 }
links = ["../../../Workers/Chat/Sources/ChatEngine/DFlash/DFlashGenerator.swift", "../../../Workers/Chat/Tests/ChatContractTests/DFlashHeavyTests.swift", "../../../Workers/Chat/scripts/bench-dflash.py"]
+++

<!-- SPDX-License-Identifier: MIT -->

Exact mode reproduced plain greedy decoding token for token on all four prompts. Fast mode (one batched verify
matmul) diverged once, at token 52 of the third prompt, where plain decode's top two logits are exactly tied; it is
a benchmark option, not the default. Only greedy requests (temperature 0) use the drafter; sampled requests and any
engine error fall back to plain decoding. Acceptance histograms per request are written to the worker's stderr.

Speed: exact mode is three times slower than plain decoding (median 14.5 against 43.7 tokens per second), though it
accepts 4.2 tokens per verify and its text was identical on all five prompts. Verifying each row with single-row
kernels costs more than the drafted tokens save on this int8 target. The drafter is therefore not declared as an asset
and Bielik ships on plain int8 decoding. The engine stays in Workers/Chat for a later run to measure fast mode at
widths 16, 8 and 5; it is re-declared only if an arm beats plain. Drafter pins for that run: speakleash/Bielik-11B-v3.0-DFlash
at f7833c78bb9b15a617959bf691e662d31ebc6c93, model.safetensors 2,348,917,352 bytes,
sha256 425db244e9c60ead4524a91a0fea5b5e53b7449aed3e31fccddb368a87738c8b.

The engine was removed from `Workers/Chat` in the 15 Nov 2026 cleanup (no model declared the drafter); it stays in git history.
