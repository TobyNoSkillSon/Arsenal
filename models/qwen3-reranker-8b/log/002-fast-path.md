+++
hypothesis = "Reusing the shared instruction-and-query prefix and batching documents speeds reranking with unchanged scores."
change = "Fast path (default since 12 Nov; ARSENAL_RERANK_PATH=stock selects the one-prompt path): prefix keys/values computed once and cached while identical, length-sorted right-padded batches, last layer for the scored token only."
measurement = "Quick checks on a busy Mac, then a clean in-process A/B on the idle Mac (night 11 to 12 Nov); exactness on 400 and 48 real job ads at FP16."
verdict = "kept"
numbers = { shared_prefix_tokens = 415, mean_prompt_tokens = 860, max_score_difference = 0.0065, top300_positions_moved = 81, stock_ads_per_s = 3.46, fast_ads_per_s = 6.70 }
links = ["../README.md", "../../../Workers/Embed/Sources/EmbedWorker/RerankFastPath.swift"]
+++

# Fast path, 11 November 2026

Workload: JobRadar's profile (Polish and English) plus instruction against 400 real ads cut to duties and requirements
(`max_tokens_per_doc` 640), M5 Max, FP16, the embed worker loaded in a test process.

Where the time goes (stock path): prompts average 860 tokens, of which 415 (48%) are the same for every ad (system
message, instruction, profile, "<Document>:"). The forward pass is compute-bound (about 46 TFLOPS on 860-token passes).
Tokenizing 400 prompts takes 5.6 s (14 ms each, about 5% of stock time); the full-vocabulary head and per-layer syncs
are under 2%. Removing the shared prefix halves the work: an upper bound of about 1.9 times.

Speed (quick checks only, interrupted by speech pauses): stock 2.8 to 3.4 ads/s; fast path 4.8 ads/s over all 400
at a batch budget of 8,192 tokens, 5.3 to 6.1 ads/s in short rounds at 2,048. Larger batches lose because the MLP's
intermediate buffers outgrow MLX's 256 MB buffer cache and are reallocated per layer; 2,048 is the default.

Exactness against the stock FP16 path: max score difference 0.0075 (mean 0.00035) on 400 ads, 0.0039 on 48. Only
15 to 20 of 48 scores are bit-identical; batching without prefix reuse gives the same, so the difference comes from the
batched matrix shapes, not the cache. Reading the logits as one-row products did not help. Because scores are
softmaxes of FP16 logits they fall on coarse steps, and near-tied ads swap places: 90 of the top 300 positions moved on
400 ads, every one an exchange between ads within one such step. That fails an "identical top 300" gate, so the path
stays opt-in. Tests: `RerankFastPathTests.swift` (plan, default suite; random-weight parity, heavy).

## Before a default flip (11 Nov 2026)

- The batch budget counts rows × padded document width, but every row also gets its own copy of the shared prefix's
  keys and values: the real attention size per layer is rows × (P + width), with P the shared length. A long profile
  with many short documents can exceed the budget's intent; count P before making the path the default.
- The cached prefix state (`prefixState`, about 147 KB per shared token: 36 layers × 8 KV heads × 128 × K and V × 2
  bytes, derived) stays resident until unload and is not in the memory Arsenal reports for the model.
- `ARSENAL_RERANK_PATH` (and its budget and prefix switches) now reaches the worker through RunnerEnvironment (commit
  069cb68). The default stays the stock path; `ARSENAL_RERANK_PATH=fast` opts in.

## Turning it on (12 Nov, before the default flip below)

`ARSENAL_RERANK_PATH=fast` must be in Arsenal's own environment: workers inherit Arsenal's scrubbed environment, not
the caller's. Exporting it in a script that talks to an already running Arsenal over MCP or HTTP changes nothing.
Start Arsenal from that environment, or `launchctl setenv ARSENAL_RERANK_PATH fast` and restart Arsenal (and
`launchctl unsetenv` plus a restart to turn it off). Unset, the stock one-prompt path runs.

## Default flip (12 Nov)

Default flipped after review on 12 Nov, after near-tie swaps were accepted on 11 Nov. Clean timing the day before (idle Mac,
AC, GPU lock, in-process A/B; raw timing notes not in the public repository): stock 3.46 ads/s, fast
6.70 ads/s at budget 2048 (1.94 times), max score difference 0.0065 on 400 ads, top 300 the same set, 219 of 300 in the
same position. The fast path is now the default; `ARSENAL_RERANK_PATH=stock` in Arsenal's environment selects the
one-prompt path (`launchctl setenv ARSENAL_RERANK_PATH stock` and restart Arsenal; `unsetenv` and restart to go back).

The prefix note above is handled: batches also keep rows × (shared tokens + padded width) within 32,768 tokens (about
134 MB of keys and values per layer at FP16, derived), which never binds on JobRadar's 415-token prefix with ads cut to
640 tokens and caps a long query with many short documents.

Installed check, 12 Nov 18:20 (Arsenal 6faa027, tag installed-2026-11-12-1818, Mac in use, indicative only): the same
48 real job ads (lab sample48, 640 tokens per ad) through the installed app's HTTP API, warm model: default (fast) 7.1 s,
6.77 ads/s; relaunched with `ARSENAL_RERANK_PATH=stock` 13.5 s, 3.56 ads/s. Max score difference 0.0039 (mean
0.0003), 46 of 48 in the same position, the top 10 the same set. Swap unchanged.
