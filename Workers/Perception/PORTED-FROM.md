# Perception worker

The family vendors four independent Swift/MLX source closures on Arsenal’s common MLX pin `901941965d82e4a216d4d117231d847d194c563d`. It does not import their apps, CLIs or download managers. `LICENSE-upstream` contains every imported source licence and the RF-DETR notice, and is collected by the existing bundle assembler.

| Closure | Repository | Immutable revision |
|---|---|---|
| SAM 3.1 image/text detector and Object Multiplex tracker | thesepehrm/sam31-swift | ce4ce6e733566cc52dec14e60c894867e1e434a3 |
| RF-DETR detection backbone/projector/decoder | mnmly/mlx-swift-rf-detr | 83941f0461313cdd1991d6873e205f613ff1be31 |
| LocateAnything vision, connector, language, PBD and processor | mnmly/mlx-swift-LocateAnything | 5245a70e736fcc46ae1d0a8baf0732854b5ce577 |
| TIPSv2 B/14 and L/14 image/text towers | mnmly/mlx-swift-tips | 222f5fa5133b6ee9272f2878fd84b7ec3cff8a17 |

Each `licenses/<target>/PORTED-FROM.md` gives the imported file list, local adaptations and asset provenance. Each model folder records checkpoint pins, SHA256s, exact bytes, header mapping and operation schemas. Native adapters and PerceptionSupport are Arsenal code.

FP16 is the serving default (every perception folder derives FP16 only); spatial/norm tensors remain half. SAM’s lookup tables are read through Embedding so stored affine packs never leak into activation arithmetic. RF-DETR keeps only the detection path; Nano has two decoder layers, no learned register-token placeholder, and a checkpoint-compatible fused decoder QKV projection. LocateAnything is adapted to the existing tokenizer/cache API, synthesizes tokenizer JSON only in a private temporary directory, and checks cancellation between decode blocks. TIPS’s native SentencePiece reader is a copy of the MLXAudioCore implementation in Workers/Voices (source licence/provenance retained); exact unusual-Unicode tokenizer parity remains unqualified.

## Mirage (MLXMirage, 8 Nov 2026)

Arsenal code, not vendored. Cactus Compute publishes no source for the Mirage vision model; `MLXMirage` reimplements the behaviour of its engine, `libcactus.a` from cactus 4.1.0 (`Cactus-Compute/cactus@4e822c9036be2eb0e47ef556df32a818bb1572ef`, macOS arm64, Apache-2.0), from that library's compiled code: the vision encoder, heads, OCR reader, decoder, greedy decoding policy, option parsing and text-to-JSON assembly. The decoder's blocks follow the maker's open Needle/Whistle code (`cactus-compute/cactus@bafcf7348607c89f30ff9fde8e59d20b76baa86f`, Apache-2.0). No engine code or binary is copied or shipped; the method, the checks against the running engine and the parity numbers are in `models/mirage/log/001-port.md`.
