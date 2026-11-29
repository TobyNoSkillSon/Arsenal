# MLXReLift

Swift MLX ports, written from the makers' PyTorch code:

- ReLift corrector, lift and corrector inputs: https://github.com/ReLift3D/ReLift @ 98b042546e13ee3abfc0ce366b0dc44cc05c0ab8
  (`relift/model.py`, `relift/features.py`, `relift/rays.py`, `relift/infer.py`). MIT, `LICENSE-upstream`.
- AllTracker `Net(16)`: https://github.com/aharley/alltracker @ c1ed462b7cfe9b4c6d07d8880ae5ed103b0848e0 (the commit ReLift pins
  as a submodule; `nets/alltracker.py`, `nets/blocks.py`). MIT, `LICENSE-upstream-AllTracker`.

## Differences from the reference

- Channels-last tensors; layer scales flattened; convolution kernels reordered at Load.
- Networks run FP16; AllTracker's flows, visibility logits, correlation lookups and convex upsampling stay float32, as
  PyTorch autocast leaves them. The corrector's sinusoids are computed in float32 and cast, as upstream.
- AllTracker computes the convex upsampling only after the last refinement step (upstream computes and discards it at
  every step).
- The lift and the corrector inputs run on the CPU in float32. Pixels are shuffled into corrector groups with a seeded
  SplitMix64 shuffle instead of a seeded CUDA generator, so groups differ from upstream's (each group is still a random
  scatter over the scene).
- The corrector runs on the requested query pixels (a sub-grid or listed points), not necessarily every pixel; the
  depth scale is still the median depth of every valid pixel of the first frame.
