# MLXSolv3R

Source: https://github.com/ubc-vision/solv3r (Apache-2.0, `LICENSE-upstream`)
Revision: ef8da34f3736d6c241b3ba3cd074073c06e90b8f (6 Nov 2026)
Weights: https://huggingface.co/jgkwak/solv3r @ c95998a2458e49232b2fbef7a247a2de9edb03fe, NVIDIA License (non-commercial,
research and evaluation only; inherited from NVIDIA's DVLT). The weights are not part of this source.

Upstream credits carried by the ported files: DVLT (NVIDIA, Apache-2.0), DINOv2 (Meta, Apache-2.0), MoGe's conv head
and UV grid (Microsoft, MIT), PyTorch3D's quaternion conversion (Meta, BSD-3-Clause).

Ported for inference only, by hand, from `solv3r/model.py`, `network/{network,block,heads,dinov2,layers,rope}.py`,
`network/cameras.py` (`pose_enc_to_extri_intri`, `quat_to_mat`, `to4x4`), `images.py` (`model_size`, `resize`) and
`export.py` (`confident_points`, `write_ply`), plus the offline solve loop of `examples/offline.py`.

## Reused from MLXDA3 (this package)

`DA3Block`, `DA3Attention` (fused `MLXFast` attention), `LayerScale`, `Mlp`, `PatchEmbed` and
`RotaryPositionEmbedding2D` have the same structure and checkpoint names as DVLT's layers.

## Local adaptations

- DINOv2's position embeddings are resized with PyTorch's antialiased bicubic (`antialias=True`, Keys a = -0.5,
  no 0.1 offset), unlike DA3's; images with PyTorch's antialiased bilinear. Both are written as separable weight
  matrices (`Solv3RResample`).
- The input injection `inj(LayerNorm(x0))` is computed once per solve; upstream recomputes it at every call (exact).
- States, encoder and transformers run FP16; the state RMS and the stopping criterion in float32; the ray head's
  linear, the depth head's bilinear resize and output convolutions, and the camera head's last linear in float32
  from the FP16 weights (upstream disables autocast there). GroupNorm statistics in float32.
- Not ported: streaming (`streaming.py`), held-view key/value caching (`cache`, `step_cached`), `add_views`,
  ray-to-camera fitting (`rays_to_pose`), the sky mask (an ONNX model) and the HTML viewer.
