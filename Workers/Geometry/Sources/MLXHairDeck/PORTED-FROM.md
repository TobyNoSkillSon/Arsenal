# MLXHairDeck

Source: https://github.com/hyz317/HairDeck (Apache-2.0, `LICENSE-upstream`)
Revision: cb20f7073419a33c9ab88f22f686fcb9060a99f0 (5 Nov 2026)
Weights: https://huggingface.co/hyz317/HairDeck @ 7d2e07c5b4b22fbffa2df58d20b242db035ed69c, Apache-2.0. The weights are
not part of this source. Its DINOv3 encoder (facebook/dinov3-vitl16-pretrain-lvd1689m) keeps Meta's DINOv3 License and
the SAM 3.1 masks of the preprocessing (Perception's SAM31, facebook/sam3.1) Meta's SAM License.

Ported for inference only, by hand, from `hairdeck/models/{setdit,imgmodel,colormodel,tokenizer}.py`,
`hairdeck/spring/chaindit.py` (`ChainDiT`, `decode`), `hairdeck/cards/{vae,tokens,codec,mesh}.py` (decoder,
`tokens_to_cards`, `clean_tokens`, `sign_token_normals`, `card_uv`, `card_vertex_colors`),
`hairdeck/infer/{image,glb}.py` (`euler_cfg`, `cards_vf`, `hair_trimesh`, `chain_trimesh`, `head_trimesh`),
`hairdeck/vis/head_proxy.py`, `hairdeck/data/{crop,illus}.py` and the hair / face rules of `hairdeck/prep/recipe.py`
with the released preset `best`.

## DINOv3

`HairDeckDINOv3` follows HairDeck's `DinoEncoder`: Meta's torch.hub ViT-L/16 (`forward_features`, the model's final
affine norm on CLS, the 4 storage tokens and the patch tokens) with the transformers-layout weights, the rope periods
rounded to bfloat16 as in Meta's checkpoint and a zero key bias. It does not reuse MLXTrellis's `DINOv3`, which
returns the last hidden state before the final norm (TRELLIS.2's feature extractor). Like it, the residual stream is
float32 and the MLP down projection runs on input scaled by an exact 1/8 (the trained ViT-L exceeds FP16's range).

## Local adaptations

- Matmuls run FP16 (upstream bf16 autocast); norms, modulation, the residual streams and the time embeddings in
  float32; the DiT output heads, the colour head and the card VAE's count head and output head in float32 from the
  FP16 weights (upstream disables autocast there).
- Noise comes from MLX's generator seeded with the request's seed (upstream: torch's CPU generator), so a seed gives
  other cards than upstream's same seed.
- The per-card brightness of the GLB colours is a fixed deterministic sequence (upstream: numpy's seeded normal).
- Preprocessing: the person matte is the alpha of the input (Arsenal's BiRefNet prepares it), not SAM 3 plus
  BiRefNet-matting; the hair and face masks are SAM 3.1's text grounding (upstream: SAM 3) with the preset's rules at
  full resolution (hair above 0.5 minus fur-dominated instances, the best face inside the largest person, the 0.2
  low-score fallback). The second, cropped SAM pass is off in the released preset and not ported.
- Not ported: VRM export and the head-turn preview (Blender), the point-cloud model, training and evaluation.
