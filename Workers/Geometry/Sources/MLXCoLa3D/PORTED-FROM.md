# MLXCoLa3D

Ported to MLX from the maker's PyTorch code; no source is vendored.

- CoLa3D (MIT), github.com/Master-cai/CoLa3D at 869c7c0a516f6eb315984d53a147807539dd5799:
  `trellis2/modules/sparse/transformer/cola3d_backbone.py` (CoLa3DBackbone, CoLa3DBlock, PartIndexEmbedder),
  `trellis2/models/sc_vaes/decomposable_vae.py` (MaskDecoder, cosine), `trellis2/utils/segment_postprocess.py`
  (standard post-process), `trellis2/utils/online_utonia.py` and `trellis2/modules/ext_backbones/utonia_extractor.py`
  (`forward_level4`, `_transform_direct`, `align_to_slat`), `trellis2/datasets/single_image.py` (crop and resize),
  `scripts/inference/run_inference.py` (`run_single_scene`, Free mode, q8 settings).
- o-voxel (MIT, in the same repository): the scan-line voxel discovery of `mesh_to_flexible_dual_grid_cpu`
  (`intersect_qef`); its QEF dual-vertex solve is not needed, because Utonia reads only the voxel set.
- Utonia (Apache-2.0 code, CC-BY-NC-4.0 weights), github.com/Pointcept/Utonia at
  5fce241d3fd943bdef2db14fdd41fff8b090d98e: `utonia/model.py` (PointTransformerV3 encoder, SerializedAttention,
  Point3DRoPE, GridPooling, Embedding), `utonia/structure.py`, `utonia/serialization/{z_order,hilbert}.py`.

TRELLIS.2's DINOv3, flows, sparse-structure decoder, shape decoder and dual-grid mesh extraction come from
`MLXTrellis` unchanged.
