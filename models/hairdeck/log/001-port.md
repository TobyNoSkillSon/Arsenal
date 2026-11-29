+++
hypothesis = "HairDeck's DINOv3 encoder, image and chain set DiTs, colour model and card VAE run in FP16 MLX within BF16 tolerance of the maker's PyTorch code, and the image pipeline gives the same cards from the same noise."
change = "Port HairDeck to the Geometry family (MLXHairDeck, SAM 3.1 from Perception) and expose image_to_hair with cards, chains and GLB, BiRefNet preparing the cut-out."
measurement = "Per-component parity on the maker's demo picture ex01.png captured from the maker's code on MPS under its bf16 autocast, and one end-to-end smoke of the default path with SAM 3.1."
verdict = "kept"
links = ["../README.md"]
numbers = { dino_rel_l2 = 0.0089, image_dit_step_rel_l2 = 0.0092, image_sample_50_rel_l2 = 0.0186, card_slots_agree = 192, vae_rel_l2 = 0.0018, vae_counts_equal = 107, color_rel_l2 = 0.0026, chain_step_rel_l2 = 0.0057, chain_sample_50_rel_l2 = 0.0162, e2e_cards = 111, e2e_chains = 10, e2e_peak_gb = 4.7 }
+++

# 001: Swift MLX port and parity (8 Nov 2026)

Port of `hyz317/HairDeck@cb20f70` with the weights `hyz317/HairDeck@7d2e07c` (four FP32 safetensors: image model
729,268,136 bytes, colour model 734,166,304, chain model 122,107,892, card VAE 32,284,540; 236, 244, 172 and 108
tensors) into the Geometry worker (`Workers/Geometry/Sources/MLXHairDeck`, adapter `GeometryWorker/HairDeckAdapter.swift`).
DINOv3 ViT-L/16 is HairDeck's own (`forward_features` with the final affine norm), not MLXTrellis's (pre-norm hidden
state); SAM 3.1 is Perception's `SAM31` target, exposed as a library product and loaded from a component directory.

## Reference

The maker's PyTorch code (torch 2.9.0, the maker pins 2.8.0) on MPS with its own `hairdeck.dev.amp` bf16 autocast,
exactly as `scripts/image_to_hair.py` runs on a Mac (`HAIRDECK_DEVICE=mps`); DINOv3 through Meta's torch.hub source
(`facebookresearch/dinov3`, main of 8 Nov 2026) with HairDeck's `hub_state_dict`. The DINOv3 weights on both sides are
the FP16 cast of `facebook/dinov3-vitl16-pretrain-lvd1689m@ea8dc28` already on this Mac (TRELLIS.2's converted
component; read only, no download); the HairDeck weights are the FP32 release (reference) and its FP16 cast (MLX).

Fixture: the maker's demo picture `data/demo_examples/ex01.png` (1000 x 1167 RGBA, an anime character already cut
out), its alpha as the person matte and a fixed box (0.18 W, 0.02 H, side 0.66 W). Capture:
`Workers/Geometry/scripts/hairdeck_capture.py`; it saves the model input and matte, the DINOv3 tokens, one image-DiT
velocity at t 0.7 (conditional and null rows) on fixed noise, the seed-0 noise and the 50-step Euler CFG-2 sample
(107 cards), the card VAE's latents, point counts and decoded features, the clean signed tokens and the colour model's
Lab output, the chain DiT's condition, one velocity at t 0.6 and the 50-step chain sample from seed-0 noise (30 chains).

## Parity (HairDeckParityTests, FP16 MLX vs the BF16 reference; quick check, one picture)

Each component gets the reference's own input. Keys and shapes are asserted before values. relL2 = ||a - b|| / ||b||.

| Component | relL2 | cosine |
|---|---|---|
| Model input crop (premultiplied Pillow bicubic, white outside) | 0 (byte-identical) | 1 |
| Person matte at 448 px (nearest) | 0 (all pixels agree) | 1 |
| DINOv3 ViT-L/16 tokens (789 x 1024) | 0.0089 | 0.99996 |
| Image DiT velocity, one step (t 0.7, cond + null) | 0.0092 | 0.99996 |
| Image DiT 50-step sample from the reference noise (chained FP16) | 0.0186 | 0.99983 |
| Card VAE decoded features (107 cards x 128 x 5) | 0.0018 | 0.9999985 |
| Clean + signed card tokens | 6e-9 | 1 |
| Colour model, Lab along every card (192 x 16 x 3) | 0.0026 | 0.9999967 |
| Chain DiT velocity, one step (t 0.6, cond + null) | 0.0057 | 0.99998 |
| Chain DiT 50-step sample from the reference noise (chained FP16) | 0.0162 | 0.99987 |

Discrete outcomes: the 50-step sample has the same 107 existing cards in the same 192 slots; the card VAE's point
counts agree on 107 of 107 cards; the chain sample has 30 chains in both. Tolerances in the test: relL2 below 1/32 and
cosine above 0.999 per component, 0.1 / 0.99 for the chained samples, a byte difference of at most 2 for the crop.

Weight-free (`HairDeckTests`, default suite): the card mesher (Bishop frames, 5-point stencil, rings, faces), `card_uv`
and `card_vertex_colors` agree with upstream's numbers to 1e-12 on a captured card as square, triangle and a 4-point
piece; Lab to sRGB with skimage 0.25's `lab2rgb` to 1e-6.

## End-to-end smoke (HairDeckEndToEndTests; quick check)

Get's base cast on the pinned files, the converted DINOv3 and SAM 3.1 components and the CLIP BPE asset as Arsenal
stores them, Load, then `image_to_hair` with the defaults on ex01.png (standing in for BiRefNet's cut-out). SAM 3.1
put the head box at (281, 62.5)-(694, 475.5); 111 cards, 10 chains, colours on; 15 s wall time for four variations
including load (not a benchmark: the Mac was in use), peak 4.7 GB (MLX), no swap growth. The GLB renders (front, side,
back, at 640 px per view) show a long pink hairstyle with twin-tail volumes and bangs over the head proxy; the maker's
seed-0 result on its looser crop has the same structure with darker ribbon tips.

Chain counts vary strongly with the seed. On the Swift run's own crop the maker's code gave 28, 16, 21, 25, 9, 12, 24,
31, 20 and 24 chains for seeds 0 to 9 (mean 21); the Swift runner gave 10, 11, 11 and 26 for seeds 0 to 3 (MLX's
generator, so other noise). Both samplers agree exactly on identical noise (above), so the difference is the noise; four
samples cannot exclude a small shift. Unverified.

## Precision and deviations

FP16 storage; matmuls FP16, norms, modulation, residual streams and the output heads float32 (upstream disables
autocast in the DiT and VAE heads; on MPS the colour head's `torch.autocast('cuda', enabled=False)` is a no-op, so the
reference runs it in bf16 while the port runs it in float32). DINOv3's residual stream is float32 (FP16 overflows, as
in TRELLIS.2's encoder). Preprocessing differences (see README): SAM 3.1 instead of SAM 3, BiRefNet's alpha instead of
SAM 3 with BiRefNet-matting, so the crop box of the full pipeline can differ from upstream's; the preset's hair and face
rules themselves are ported and tested. Not compared: SAM 3.1 against SAM 3 masks (SAM 3 is not on this Mac).

## Download

1.62 GB (decimal) of `hyz317/HairDeck` (the files above, the token, latent and chain statistics, two demo pictures);
DINOv3, SAM 3.1 and the CLIP BPE files were already on this Mac. The SAM 3.1 component conversion at Get
(`NativeSAM31.convertComponent`, the sam3.1 folder's own `cast:sam31-fp16-v3`) was not run here: Meta's 3.5 GB
checkpoint is not in a local store and the download budget did not cover it, and the raw DINOv3 asset (FP32) was not
cast through `convertTree` here either (the FP16 copy on this Mac is already converted); the end-to-end smoke used the sam3.1
model's already converted snapshot.
