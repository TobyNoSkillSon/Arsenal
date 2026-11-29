+++
hypothesis = "Mirage's closed engine can be reconstructed from its compiled code and ported to MLX so that every component matches a verified reference of the engine's maths on the maker's own full-precision weights."
change = "Reconstruct the vision encoder, heads, OCR reader, decoder, decoding policy and JSON assembly from the engine's ARM64 code; port to Swift MLX in the perception worker with a describe_image operation."
measurement = "Per-component relative L2 and cosine against the NumPy reference on mirage.safetensors rounded to FP16, on saved inputs from three images; teacher-forced token agreement; one end-to-end smoke; JSON agreement with the maker's 2-bit engine as a diagnostic."
verdict = "kept"
numbers = { components_checked = 39, worst_block_rel_l2 = 0.00175, worst_encoder_tokens_rel_l2 = 0.00696, decoder_teacher_forced_agreement = "771/771", weights_downloaded_mb = 238 }
links = ["../README.md"]
+++

# Port, 8 November 2026

## Source and decisions

- Weights: `Cactus-Compute/mirage@3d03cee88c0acbe4e71b94b567ab14e6e55f40c9`, `mirage.safetensors` (FP32, 583 tensors, 54,078,804 parameters), `mirage.cact` (the maker's 2-bit/4-bit deployment export, 806 records) and `config.json`. Downloaded into the Hugging Face cache: 216 + 21.6 MB, plus the 3 MB macOS engine library for reference runs (about 0.24 GB in all).
- Arsenal ships `mirage.safetensors` cast to FP16 at Get (`cast:mirage-v1`). The quantized `.cact` is never expanded to 16-bit (coordinator decision, 8 Nov, keeping Arsenal's rule); from it Get copies only four non-weight tables: the SentencePiece tokenizer dump (record 805), the OCR character codepoints (804) and the Hadamard-MLP permutations (226, 227). The engine never reads the 41 `mtp_*` / `name_head` tensors (they are absent from its own export): they are left out, leaving 542 tensors and 51,256,946 parameters (the card's 51.3M).
- Licence: Apache-2.0 for the weights (card) and the engine. No restriction on a public release.

## Reference: the engine, reconstructed

The maker publishes no source for Mirage's vision model. The open repositories (`cactus-compute/cactus` incl. all branches, `cactus-compute/engine`, the PyPI sdist) hold only the text model Needle (JAX), whose blocks the decoder shares. The engine ships as `libcactus.a` with C++ symbols (cactus 4.1.0, macOS arm64). Method, all in ignored `lab/`:

1. Disassembled the object with relocations; relinked the static library into a symbolised dylib so lldb can stop at every engine function (output byte-identical to the shipped library).
2. Read the encoder, heads, reader, decoder, decoding policy and JSON assembly from the code into NumPy references with specs, each checked against the running engine by capturing its own buffers at function entry and exit (with the engine's dequantized `.cact` weights, so the comparison is like for like):
   - encoder: stem, body and level memory to float32 rounding (rel L2 ≤ 1e-6); attention blocks ≤ 1.9e-3 (the engine's int8 activation rounding); letterbox and resize byte-exact on all paths;
   - heads: dense head ≤ 6e-7, peaks bit-exact, masks ≤ 3e-7, OCR crops, windows and strings exact;
   - decoder: each layer cos ≥ 0.99999, the full token sequence identical on cats, near-tie flips only elsewhere (logit margins under 0.3);
   - options and JSON: 48 of 48 captured calls byte-identical, every line kind and edge case, NMS, all mask formats.
3. Chained the four references end to end: from raw RGB with the `.cact` weights they reproduce the engine's record for cats and invoice (boxes within 1 unit, scores within 0.003); on street a scene-line near-tie flips ("restaurant" vs "bar") and the record diverges from there.

The CPU-side Swift code (options, JSON assembly, masks, tokenizer, keyword trie, loop guard, generation control, resize, peaks, crops, CTC) was then checked byte for byte against those captures (`Workers/Perception/Tests/PerceptionTests/MirageCPUTests.swift` keeps a 259 KB subset as the fast test). Two engine-faithful details differ from the Python reference: the slot Fourier constant (π/1000 one ULP high) with Apple's `sincos`, and ASCII-only keyword case folding.

## Precision in the port

FP16 weights and activations, with these float32 parts: every norm's reduction (residual streams carry outlier channels near 25,000); the decoder's 4 mHC lanes and its block residual stream (512 floats per token; the stream reaches about 2.3e5, beyond FP16); the Hadamard MLP (weights of a few KB, maps near 4.7e4); the OCR reader (its gated time blocks reach 1.4e8; about 2M parameters, read as float32 copies); the dense head's 10-channel output, peak picking and all coordinate maths on the CPU; tied logits. The trained int8 rounding of the unit-RMS lanes before mHC mixing is kept: it is part of the model's arithmetic (QAT). The HConvGLU's banded channel filters between Walsh transforms are folded once at load into three dense 512×512 maps per block (exact algebra, products formed in float32 and stored FP16). The first parity run found two bugs, fixed: stem stages handed to the heads shifted by one level, and NaN from FP16 overflow in the reader and decoder streams (both now caught by the heavy check).

## Parity (heavy check `MirageParity`)

Recipe: `lab/re/parity_fixture.py` runs the verified NumPy reference with `mirage.safetensors` rounded to FP16 (float32 maths, int8 lane rounding kept) on cats (COCO 39769), street (COCO 397133) and a rendered invoice, saving every component's inputs and outputs once. The Swift port replays each component on those saved inputs (`scripts/test.sh --heavy --filter MirageParity` with `MIRAGE_SOURCE`, `MIRAGE_SNAPSHOT`, `MIRAGE_PARITY`), M5 Max, 8 Nov 2026, Mac in use. Measured relative L2 / cosine, worst of the three images:

| component | rel L2 | cosine |
|---|---|---|
| stem stages 1–3 | 1.75e-3 | 0.999999 |
| each of 16 body blocks | 1.47e-3 | 1.000000 |
| each of 12 attention blocks | 6.08e-4 | 1.000000 |
| encoder tokens, free-running from the canvas | 6.96e-3 | 0.999976 |
| dense head output (content cells) | 1.61e-3 | 0.999999 |
| dense features | 1.29e-3 | 0.999999 |
| mask prototypes | 1.46e-3 | 0.999999 |
| mask coefficients | 1.00e-3 | 0.999999 |
| object masks | 2.45e-4 | 1.000000 |
| OCR reader logits (cats, invoice) | 4.8e-6 | 1.000000 |
| slot memory rows | 3.44e-4 | 1.000000 |
| decoder logits, first 24 steps, teacher-forced | 1.80e-3 | 0.999998 |

Decoder next-token choice, teacher-forced over the whole reference sequences: 239/239 (cats), 380/380 (street), 152/152 (invoice).

## End-to-end smoke (one run, `describeSmoke`)

The full `describe_image` path in Swift against the NumPy FP16 reference on the same three images: identical scene, object names, positions, attributes, relations, reasoning and OCR strings; boxes within 1 unit of 1,000; scores within 0.004.

Diagnostic only, against the maker's 2-bit engine (`cactus.Mirage().describe`, the same images): the records differ in content, because the 2-bit export computes materially different features (final encoder tokens cos 0.67 between the two weight sets). Cats: the engine says two "dog"s, a white and a blue "tag" and a blanket; Arsenal (FP16 of the full-precision weights) says two "puppy"s ("gray and white striped"), a "logo", a "tag" and a blanket. Both weight sets call the cats dogs. Street: engine "restaurant" with bowls and cups, Arsenal "dining room" with a man, plates and bottles. Invoice: both read all five lines; the engine reads "Date: 8 November 2026", Arsenal "Date. 8 November 2026" and the customer line with a period after "Customer".

## Review fixes, 8 Nov 2026

- Images more than 64 times wider than tall (or the reverse) are refused as `invalid_request`: a 16,000,000 × 1 image passed the megapixel cap and its resize buffers alone would have needed many GB. A text line's reader strip is capped at 8,192 columns (37 windows; the engine has no cap, so only longer lines differ, by being squeezed), and reader windows run in GPU graphs of at most 8. Fast tests: `MirageReviewTests`.
- The encoder's residual stream is float32 too (its outliers reach about 25,000, 40% of FP16's range). Parity re-run: every component still at or under rel L2 1.8e-3; free-running encoder tokens 6.08e-3 (cats), 3.91e-3 (invoice), 6.19e-3 (street), cos ≥ 0.99998; decoder agreement unchanged, 771/771.
- `peakBytes` now counts the derived matrices (built at Load: HConvGLU folds, float32 reader copies, transposed embedding; 163 MB resident with the weights) plus an activation allowance of 192 MiB. The heavy smoke measured the largest MLX peak above resident at 127.5 MB over the three images (quick check, Mac in use) and fails if a run exceeds the allowance.

## Not checked

- The `form` / extract path (constrained fields with probabilities) is not ported; the input schema does not accept `form`.
- No benchmark quality (COCO, OCR) for either weight set; three test images only.
- Speed and memory were not measured (Mac in use).
- The loop guard's repeated-line stop never fired on a real image; it is tested on synthetic logits only.
- The options reader follows the engine's messages on 56 cases but is a JSON parser, not the engine's raw key scanner (duplicate keys untested).
- Random-weight graph checks are not offered for this architecture (Load refuses random weights).
