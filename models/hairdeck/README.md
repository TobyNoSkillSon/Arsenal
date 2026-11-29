# HairDeck

Turns one picture of a character into stylised hair cards, the textured strips game and VTuber avatars build their hair
from, with a colour along every card and the spring-bone chains that make the cards swing. HairDeck (Yuze He, Yixiang
Wei, Wang Zhao, Chuhao Chen, Yanning Zhou and Yong-Jin Liu; Tsinghua University, CMU and CUHK; arXiv 2610.40599,
2026) represents each card by one token and generates the whole hairstyle at once with a set diffusion transformer.

`image_to_hair` takes `image` (a character with the head visible), `seed` (0), `variations` (1 to 4 hairstyles, seeds
`seed`, `seed + 1`, …), `steps` (50 Euler steps), `cfg` (2, classifier-free guidance), `chains` (true) and `colors`
(true; off: one hair colour, the median of the darker half of the hair pixels). Before it runs, Arsenal's BiRefNet
cuts the character out (`[op.prepare_image]`); its alpha is the person matte. Outputs, in the model's head frame
(metres, y up, face toward +z):

- `model_input` (`model_input.png`): the 448 px head crop the model read.
- `cards-S` (`cards_seedS.json`): per card its `shape` (square or triangle), `seq` (control points: x, y, z, width,
  thickness and the unit root width direction) and `colors` (16 sRGB colours from root to tip), as upstream's
  `cards_to_json`.
- `hair-S` (`hair_seedS.glb`): the cards as one mesh (4 vertices per control point, per-card UVs: u across the width,
  v along the card; the colours in COLOR_0; double-sided PBR material) and a grey head-proxy ellipsoid as separate
  nodes.
- `hair-chains-S` (`hair_seedS_chains.glb`): the same with the chains drawn as orange tubes and joint spheres.
- `chains-S` (`chains_seedS.json`): per chain its 8-point `path`, `joints` (2 to 20, spaced evenly along the path),
  `n_joints` and `stiffness` (0 to 1).
- `variations` (seed, card count, chain count, colours on or off), `box` (the head crop in input pixels), `notes`
  (`input_alpha`, `box_from_low_scores`, `no_hair`, …).

## Pipeline and precision

SAM 3.1 finds the hair, the face, the person and fur with text prompts on the input (a cut-out composited on black);
the released preset's rules pick the masks (every hair instance above 0.5 except those lying mostly on fur, the best
face inside the largest person, a 0.2 fallback when neither passes), and their box, squared with an 8 % margin, is cut
from the input matted on white and resized to 448 px (Pillow's bicubic). DINOv3 ViT-L/16 reads the crop (789 tokens).
The image set DiT (768 wide, 12 blocks, 182M) denoises 192 card tokens of 40 values (root, 32-d card latent, root width
direction, shape, existence) by rectified flow; the card VAE's decoder (8M) turns each existing token into a polyline
with width and thickness; the colour model (the image network with a colour head, 184M) gives 16 CIELAB colours along
every card; the chain DiT (384 wide, 8 blocks, 31M) generates up to 48 chains from the card tokens (Euler 50, CFG 2).
Cards are meshed with Bishop frames as upstream.

Get downloads the FP32 release (1.62 GB of the 2.45 GB repository: the point-cloud model, test data, avatar and media
are not needed), DINOv3 (1.21 GB) and SAM 3.1 (3.50 GB) and stores one FP16 base snapshot with both encoders inside
(`components/`), about 3.2 GB. The SAM 3.1 download (3.5 GB) happens even when the SAM 3.1 model is already
installed: HairDeck keeps its own converted copy so it never depends on another model being present. Everything runs in FP16 in the Geometry worker (`Workers/Geometry/Sources/MLXHairDeck`,
SAM 3.1 from `Workers/Perception/Sources/SAM31`); norms, the residual streams and the small output heads (the DiT and
colour heads, the card VAE's count and output layers) compute in float32, where upstream turns autocast off; DINOv3's
residual stream is float32 because the trained ViT-L exceeds FP16's range. int8 and int4 are not offered.

## Sources and licences

- Weights: `hyz317/HairDeck@7d2e07c`, Apache-2.0. Code: `hyz317/HairDeck@cb20f70` (Apache-2.0), ported by hand to MLX
  Swift; see `Workers/Geometry/Sources/MLXHairDeck/PORTED-FROM.md`.
- DINOv3 ViT-L/16 (`facebook/dinov3-vitl16-pretrain-lvd1689m@ea8dc28`, the revision TRELLIS.2 pins): Meta's DINOv3
  License (`LICENSE-DINOv3.md`). SAM 3.1 (`facebook/sam3.1@daa6319`, the sam3.1 folder's revision): Meta's SAM License.
  Both are gated: Meta approves each request on Hugging Face. Neither forbids commercial use outright, but both bind
  every redistribution to their terms and exclude ITAR and other trade-controlled uses, so Arsenal marks the model
  non-commercial as it does TRELLIS.2 and SAM 3.1.
- BiRefNet (MIT) prepares the cut-out; it is its own model and must be installed.

## Checks

Per-component parity with the maker's PyTorch code on MPS under its bf16 autocast, on the maker's demo picture:
`log/001-port.md`. Weight-free: `HairDeckTests` (every released tensor's mapping, the card mesher, UVs, colours along
cards and Lab to sRGB against upstream's own numbers, token cleaning and signing, chain decoding, the crop rule, the
preset's hair and face selection, the GLB container, request limits; heavy: the graph's shapes and the whole adapter at
miniature size with random weights). Heavy and weight-gated: `HairDeckParityTests`, `HairDeckEndToEndTests`.

## Not ported

VRM export and the head-turn preview (they run Blender with the VRM add-on), the point-cloud-conditioned model, the
evaluation and training code. Differences from upstream: SAM 3.1 instead of SAM 3 for the masks, BiRefNet's cut-out
instead of SAM 3 with BiRefNet-matting for the person matte, MLX's random generator (a seed gives other hairstyles than
upstream's same seed) and a fixed per-card brightness sequence in the GLB colours.
