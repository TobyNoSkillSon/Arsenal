+++
hypothesis = "CoLa3D's Free mode (q8) runs in MLX on TRELLIS.2's Arsenal modules plus a ported Utonia encoder, decomposition head, o-voxel voxel pass and post-process, within BF16 tolerance of the maker's code per component."
change = "Port CoLa3D to the Geometry family (MLXCoLa3D, CoLa3DAdapter) and expose image_to_3d with a multi-node scene GLB and a preview."
measurement = "Weight comparison with TRELLIS.2 by HTTP range reads; per-component parity on small fixed tensors against the maker's code (bf16 on MPS, and FP32 on the CPU where cheap); exact checks of the voxel set, serialization codes and post-process against the maker's code; random-weight run of the whole adapter."
verdict = "kept"
links = ["../README.md"]
numbers = { structure_flow_rel_l2_vs_fp32 = 0.0076, smoke_objects = 4, head_logits_rel_l2_vs_fp32 = 0.0064, head_points_rel_l2_vs_fp32 = 0.0094, utonia_rel_l2_vs_fp32 = 0.0013, shape_flow_rel_l2_vs_fp32 = 0.0097 }
+++

# 001 Port (8 Nov 2026)

## Source and variant

- Weights: HF `mastercai/CoLa3D@470083aa` (no licence stated on the card), the maker's default q8 family:
  `cola3d_free_q8.pt`, `ss_flow_q8.pt`, `slat_flow_q8.pt`, `geometry_decoder.pt`; FP32 torch archives. Utonia:
  `Pointcept/Utonia@9457f025` `utonia.pth` (CC BY-NC 4.0). Code: `Master-cai/CoLa3D@869c7c0a` (MIT),
  `Pointcept/Utonia@5fce241d` (Apache-2.0). Settings from `configs/inference/q8.json` (Free mode, 1024 shape latent
  on the 64³ structure, post-process "standard", online Utonia without colour or normals).
- Free mode needs Utonia, which the brief's size estimate did not include: one q8 variant plus Utonia is 13.29 GB
  (12.38 GiB).

## Weights against TRELLIS.2 (no redundant download)

Read by HTTP range requests from the remote archives (pickle opcodes only, `lab/scripts/remote_pt.py`) and compared with
Arsenal's local TRELLIS.2 FP16 snapshot (`lab/parity/weights-vs-trellis.json`):

| CoLa3D | TRELLIS.2 | keys and shapes | values (24 sampled tensors) |
|---|---|---|---|
| ss_flow_q8 | ss_flow_img_dit_1_3B_64 | identical (+ a precomputed `rope_phases` buffer) | fine-tuned: rel L2 0.6–2.5 % per tensor, 5–50 % of values equal after bf16 rounding |
| slat_flow_q8 | slat_flow_img2shape_dit_1_3B_1024 | identical | fine-tuned: rel L2 0.6–3.4 % |
| geometry_decoder | shape_dec_next_dc_f16c32 | identical | fine-tuned: rel L2 0.6–4.2 % |

All three are fine-tuned, so they are downloaded; the architecture is TRELLIS.2's, so the runner reuses MLXTrellis
unchanged. The structure decoder and DINOv3 are TRELLIS.2's own (not shipped by CoLa3D).

## Precision

FP16 throughout, as Arsenal's TRELLIS.2 (the maker runs the flows and head in bf16 and Utonia in FP32). Get casts the
FP32 archives once; no tensor overflows FP16 (checked per tensor at Get). Norms, RoPE, attention softmax and mask scores
in float32.

## Parity (quick checks on small fixed tensors, 8 Nov, M5 Max)

References: the maker's modules imported directly, bf16 on MPS (`lab/scripts/ref_*.py`). Kernel stand-ins only where
the maker's code needs CUDA: flash_attn varlen → per-segment SDPA, spconv SubMConv3d → dense conv3d on the bounding
grid. Relative L2 (‖a−b‖/‖b‖) and cosine, port FP16 vs reference:

| Component | vs maker bf16 (MPS) | vs maker FP32 (CPU) | maker bf16 vs maker FP32 |
|---|---|---|---|
| Head input fusion (3,000 tokens) | 0.23 %, 0.999997 | | |
| Part queries | 0.18 %, 0.999998 | | |
| Head block 0, points / queries | 0.39 % / 0.82 %, 0.99999 | | |
| Head final points | 3.6 %, 0.99936 | 0.94 %, 0.99996 | 2.7 %, 0.99963 |
| Head final queries | 0.35 %, 0.999994 | 0.057 %, 1.0000 | 0.33 %, 0.999995 |
| Mask logits (sign agreement 99.6 %) | 2.4 %, 0.99971 | 0.64 %, 0.99998 | 1.9 %, 0.99982 |
| Utonia stage-4 features (56,580 voxels → 190 points; grid order exact) | 0.87 %, 0.99996 | 0.13 %, 0.999999 | |
| Shape (SLat) flow, one forward (600 tokens) | 8.8 %, 0.9961 | 0.97 %, 0.99995 | 8.8 %, 0.9961 |
| Sparse-structure flow, one forward (16³) | 2.9 %, 0.99957 | 0.76 %, 0.99997 | 2.9 %, 0.99958 |

The port sits closer to the maker's FP32 than the maker's own bf16 run does; the larger bf16 numbers are the
reference's rounding over 6 head blocks and 30 flow blocks.

Exact checks (fast tests, `CoLa3DTests`): the 1024³ voxel set of 16 triangles equals o-voxel's own `intersect_qef`
compiled with Eigen (35,383 voxels, SHA-256 match); z-order, Hilbert and transposed codes equal Utonia's; the standard
post-process reproduces the maker's parts, primary labels and multi-hot on a 48-voxel case; checkpoint layouts match the
headers by SHA-256 of their name=shape lists.

Not compared directly: the geometry decoder and sparse-structure decoder need the maker's CUDA sparse convolutions;
they run TRELLIS.2's already-qualified Arsenal path with CoLa3D's weights (identical layout).

## End-to-end smoke (one run, 8 Nov, debug test build)

The maker's demo picture (`assets/demo/image.png`, a 648×484 furniture cutout), seed 123, 12 steps, through the adapter
with the trained weights (`CoLa3DParityTests.sceneSmoke`, under the GPU lock): 4 objects, the sofa, the coffee table and
the two armchairs, each a clean separate mesh in the picture's layout (287k, 375k, 251k and 986k raw dual-grid faces;
scene.glb 44 MB). 588 s in a debug build: image encoding 2 s, structure flow 16 s, shape flow 37 s, scene decode and
voxelization 40 s, Utonia 130 s, head 0.3 s, per-object decoding 28 s, and about 334 s writing the outputs (GLB normals
and the preview rasterizer: host loops over 1.9 M faces). The run asked for a 2,000,000-face budget and the objects
total 1,898,673 faces, so the simplifier returned at once and did not run. Peak MLX memory 18.8 GB; swap unchanged.
These are debug-build times, not a speed measurement. The default 300,000-face path (which simplifies) is untimed; it is
to be timed in the installed release build.

The preview camera faces the picture's side (CoLa3D scenes face −Z in glTF axes); the rendered preview was inspected.

## Random-weight run

The whole adapter at toy widths (`CoLa3DLabTests`, debug build): 24.5 s to the objects, then about 200 s in Arsenal's
QEM simplifier, which does its topology work on the host and is slow in debug builds.

## pipeline.json through Get (11 Nov 2026)

TRELLIS.2's `pipeline.json` is now the pinned asset `cola3d-trellis2-pipeline`, which Get copies into the weights
(`components/cola3d-trellis2-pipeline`), because the installed app ships no model-folder runtime data: the installed
CoLa3D failed at Load when it looked for the file in the folder. Existing installs re-Get once (about 14.6 GB).
