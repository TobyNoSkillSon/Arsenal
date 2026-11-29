# CoLa3D

CoLa3D turns one picture of several objects (a furniture group, a room corner, a tabletop) into a separate 3D mesh for
each object, all placed in one shared frame as they stand in the picture. It was made by Xudong Cai, Yongcai Wang,
Deying Li (Renmin University of China) and Chuanxia Zheng (NTU PVG), NeurIPS 2026. It is built on TRELLIS.2: fine-tuned
TRELLIS.2 flows generate the whole scene's latent, a 6-layer decomposition transformer reads that latent together with
Utonia point features of the decoded scene and the picture's DINOv3 tokens, and splits it into up to 8 object latents,
each decoded to its own mesh. About 3.7 billion parameters in all.

## What it is for

Scene-level single-image 3D where the objects must stay separate: each comes back as its own mesh, so it can be moved,
deleted or replaced in a 3D tool while the rest keeps its layout. On 3D-FRONT scenes the paper reports Chamfer distance
0.0075 and F-score 0.926 against SAM 3D's 0.0104 and 0.889 *(paper, table 1; not measured here)*.

- Room corners and furniture groups for layout, staging and set dressing
- Tabletop and product groupings that need one mesh per item
- A starting scene for editing: swap one chair, keep the rest

## Inputs and outputs

### `image_to_3d` (default)

Finds the objects in the picture and returns one GLB with a node per object.

| Field | Type | Required | Notes |
|---|---|---|---|
| `image` | file `{"path": …}` | yes | PNG or JPEG of the objects with the background removed (transparent). Arsenal runs BiRefNet `remove_background` first when it is installed. |
| `seed` | integer | no | 0 to 4294967295, default 42 |
| `steps` | integer | no | 1 to 100, default 12 (sampling steps of each flow) |
| `target_faces` | integer | no | 1000 to 2000000, default 300000: the face budget shared by all objects |

Returns `files`: `mesh` (`scene.glb`, model/gltf-binary: one node, mesh and flat-coloured material per object, Y-up, in
the scene's shared frame) and `preview` (`preview.png`, 768 px, the objects in their colours); and `objects`, the number
of objects (1 to 8).

The picture is cropped to a square around its visible pixels and resized to 512 px for the image encoder (its 1024
condition is that 512 picture upsampled, as the maker's code does).

## Run it

MCP: `arsenal_run(model:"cola3d", input:{"image":{"path":"/abs/scene.png"}})`

HTTP (`ARSENAL_URL` is `http://127.0.0.1:<port>`, the port from `status.json` in Arsenal's support folder; local HTTP
needs no key): `curl -s "$ARSENAL_URL/arsenal/v1/models/cola3d/ops/image_to_3d" -H 'Content-Type: application/json' -d '{"image":{"path":"/abs/scene.png"},"seed":42}'`

## Limits

- Free mode only: the model decides what the objects are. The maker's Point and Mask prompt modes are not ported.
- At most 8 objects (the maker's default q8 variant); the q20 variant (up to 20) is not offered.
- Geometry only, without textures: each object gets a flat colour so the objects read apart.
- Hidden backs and occluded parts are invented; small or heavily occluded objects can merge with a neighbour.
- A seed gives a different (equally valid) result than the maker's CUDA code with the same seed.

## Licence and credit

`LicenseRef-CoLa3D-Unstated`, not for commercial use. CoLa3D's code is MIT (github.com/Master-cai/CoLa3D), but its
Hugging Face weights (mastercai/CoLa3D) state no licence, so their terms are unclear: use them for your own experiments.
The Utonia point encoder (Pointcept/Utonia) is CC BY-NC 4.0, non-commercial. TRELLIS.2's sparse-structure decoder
(microsoft/TRELLIS-image-large) is MIT. The DINOv3 ViT-L/16 image encoder is under Meta's DINOv3 License
(LICENSE-DINOv3.md here), gated on Hugging Face: accept Meta's terms on its page and add a read token in Settings.

Cite: Cai, Wang, Li and Zheng, "CoLa3D: Composable Latent 3D Decomposition", NeurIPS 2026.

## Links

- Model card: https://huggingface.co/mastercai/CoLa3D
- Code: https://github.com/Master-cai/CoLa3D
- Paper: https://arxiv.org/abs/2611.03533
- Project page: https://master-cai.github.io/CoLa3D/

## How Arsenal runs it

- Source pins: mastercai/CoLa3D@470083aa (cola3d_free_q8.pt, ss_flow_q8.pt, slat_flow_q8.pt, geometry_decoder.pt; FP32
  torch archives, read opcode by opcode at Get, never executed), Pointcept/Utonia@9457f025 (utonia.pth),
  facebook/dinov3-vitl16-pretrain-lvd1689m@ea8dc286, microsoft/TRELLIS-image-large@25e0d31f (structure decoder).
  The latent normalization and sampler settings are TRELLIS.2's own `pipeline.json` (microsoft/TRELLIS.2-4B@af44b45f),
  a pinned asset Get copies into the weights.
- Precision: FP16 only. Get casts every FP32 source to FP16 once (`cast:geometry-cola3d-v1`); norms, rotary angles,
  attention softmax and mask scores compute in float32. int8 and int4 are not offered.
- Runner: the Geometry worker (`Workers/Geometry/Sources/MLXCoLa3D`). The flows, structure decoder, geometry decoder,
  DINOv3 and dual-grid mesh extraction are TRELLIS.2's Arsenal modules running CoLa3D's fine-tuned weights; Utonia (a
  PointTransformerV3 encoder), the decomposition head, the 1024³ surface voxelizer (o-voxel's scan-line pass) and the
  segmentation post-process are new. Objects are simplified to the face budget with Arsenal's QEM simplifier.
- Checks: per-component parity with the maker's code and the end-to-end smoke are in `log/001-port.md`. On the
  maker's demo picture it returned the four pieces of furniture (sofa, table, two armchairs) as separate meshes; peak
  MLX memory was 18.8 GB.
