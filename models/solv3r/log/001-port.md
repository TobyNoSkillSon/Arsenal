+++
hypothesis = "Solv3R's encoder, solver block and heads run in FP16 MLX within BF16 tolerance of the maker's PyTorch code, and the adaptive solve stops at the same call."
change = "Port Solv3R to the Geometry family (MLXSolv3R, reusing MLXDA3's DINOv2 layers) and expose reconstruct with scene.ply, cameras.json and per-view depth."
measurement = "Per-component parity on four desk views captured from the maker's code on MPS in BF16, and one end-to-end smoke with Get's cast on eight views."
verdict = "kept"
links = ["../README.md"]
numbers = { encoder_rel_l2 = 0.0172, one_call_rel_l2 = 0.0056, state_16_calls_rel_l2 = 0.0165, depth_rel_l2 = 0.0031, pose_encoding_rel_l2 = 0.0009, adaptive_stop_calls = 18, e2e_points = 762048, views_32_calls = 21, views_32_peak_gb = 4.6 }
+++

# 001: Swift MLX port and parity (8 Nov 2026)

Port of `ubc-vision/solv3r@ef8da34` with the weights `jgkwak/solv3r@c95998a2` (`solv3r.safetensors`, 469,484,684
bytes, sha256 `3cf9f215…4cb4`, 363 FP32 tensors) into the Geometry worker (`Workers/Geometry/Sources/MLXSolv3R`,
adapter `GeometryWorker/Solv3RAdapter.swift`). Offline `reconstruct` only.

## Reference

The maker's PyTorch code (torch 2.15) on MPS: weights cast to BF16 and the solve under MPS BF16 autocast, which is the
maker's own CUDA protocol (LayerNorm promotes to float32, the residual stream stays float32). The three tiny output
layers upstream runs with autocast off (ray head linear, depth output convolutions, camera head last linear; under
2 MB) keep FP32 weights and run outside autocast. DINOv2's antialiased bicubic position-embedding resize is not on MPS
and ran on the CPU (one 37 x 37 x 768 tensor). No FP32 execution of the model otherwise.

Fixture: four views of the maker's `examples/data/desk` (0000, 0024, 0048, 0072), 504 x 378 JPEGs, so the model size
is 378 x 504 (27 x 36 patches, 977 tokens per view). Capture: `Workers/Geometry/scripts/solv3r_capture.py`; it saves the
preprocessed images, interpolated position embeddings, encoder tokens, x0, positions, the state after 1, 2, 8, 16, 32
and 64 calls with every call's relative change, the adaptive stop, both head transformers' features and every head
output on the reference's 16-call state, and the cameras. The reference stops adaptively (tau 0.02) at call 18 (the
paper's mean is 17.5).

## Parity (Solv3RParityTests, FP16 MLX vs the BF16 reference; quick check, one fixture)

Each component gets the reference's own input. Keys and shapes are asserted before values. relL2 = ||a - b|| / ||b||.

| Component | relL2 | cosine |
|---|---|---|
| Position embeddings (antialiased bicubic, 37 -> 27 x 36) | 0.0012 | 0.9999993 |
| Encoder patch tokens (DINOv2 ViT-B/14, from the images) | 0.0172 | 0.99985 |
| x0 (view tokens + patches) | 0.0002 | 0.99999994 |
| One solver call (x0 -> z1) | 0.0056 | 0.999985 |
| State after 8 calls (chained in FP16) | 0.0125 | 0.99992 |
| State after 16 calls (chained in FP16) | 0.0165 | 0.99986 |
| Ray head transformer features | 0.0032 | 0.999995 |
| Depth head transformer features | 0.0031 | 0.999995 |
| Rays | 0.0013 | 0.9999992 |
| Depth | 0.0031 | 0.999995 |
| Depth confidence | 0.0045 | 0.999993 |
| World points | 0.0033 | 0.999995 |
| Pose encoding | 0.0009 | 0.9999996 |
| Camera-to-world | 0.0014 | 0.9999991 |
| Intrinsics | 0.0010 | 0.9999998 |
| End to end, depth (images -> 16 calls -> heads, all MLX) | 0.0087 | 0.99996 |
| End to end, pose encoding | 0.0018 | 0.9999988 |

Per-call relative change, MLX vs reference: 0.7623/0.7624, 0.4707/0.4723, 0.3248/0.3261 … 0.0242/0.0250 at call 16
(within 3.5 % of each other at every call). Adaptive stop: call 18 in both.

Tolerances in the test: relL2 below 1/32 and cosine above 0.999 per component (BF16-level), 0.05 / 0.998 for the
chained states, 0.1 / 0.99 end to end, 1/256 for the float32 position embeddings (the gap is BF16 versus FP16
rounding of the stored parameter).

## End-to-end smoke (Solv3REndToEndTests, once)

Get's `cast:geometry-solv3r-v1` on the released checkpoint (363 tensors, all FP16), Load, then `reconstruct` with the
defaults on eight desk views (0000 to 0084, every 12th): converged after 17 calls, 762,048 points in `scene.ply`
(11.4 MB), eight `view-N.safetensors` (0.76 MB each), `cameras.json`. View 0's camera is the identity; the camera path
is a smooth arc. Peak MLX memory 4.1 GB; no swap growth. Rendered from view 0 and from above, the cloud shows both desks,
the chairs and the floor plane fused consistently across views (rendering checked by eye, not kept).

## Bug found and fixed

The state rescale multiplied by `target_rms / rms` in FP16. With a near-zero state (the miniature graph's zero gates)
the factor reached 1e6, FP16 infinity, and every output became NaN; upstream multiplies in BF16, which has the range.
The rescale now multiplies in float32. Covered by `Solv3RTests.miniatureReconstructionWritesSceneCamerasAndDepth`.

## Review fixes (8 Nov, after a fresh review)

- Output budget: with 60 or more views and depth maps on, the full-resolution maps took the whole 60 MiB and the point
  cap fell to its floor. The cloud now comes first (its requested size, at least half the budget with maps on) and the
  depth maps take the rest at the finest stride that fits (`depth_stride`). With the defaults, 64 views keep 2 million
  points and maps at every second pixel; 32 views keep 2 million points and full maps (`Solv3RTests.outputBudgetKeepsThePointCloud`).
  The 60 MiB bound stays because a client may take the files inline (64 MiB); file URLs alone would allow 4 GiB.
- One bad pixel no longer fails the job: pixels with non-finite or non-positive depth, non-finite confidence or a
  non-finite point are left out of the cloud and counted in `invalid_pixels`; the confidence quantile is taken over
  usable pixels, as upstream's masked `confident_points`. The confidence exponent is capped at 15 like the depth
  exponent (upstream leaves it uncapped; it changes values only above 3.3 million). Depth files clip at FP16's 65,504.
  Only non-finite cameras, or a view without one usable pixel, fail (`Solv3RTests.invalidPixelsAreDroppedOneByOne`).
- Search: "3d" and "point cloud" (two words) reach `reconstruct` (`MCPSearchTests.threeDAndPointCloudReachReconstruction`).
- Parity after these changes: unchanged (same numbers as above), 16 heavy tests passing.

## 32-view smoke (8 Nov, once)

32 views made from the eight desk frames above, four 75 % corner crops of each (378 x 284, the same 4:3 aspect, so
the model size is 378 x 504 and the solve holds 32 x 977 = 31,264 tokens, as 32 photos would). Adaptive defaults:
converged after 21 calls (last change 0.018), 0 invalid pixels (the FP16 state stays finite), 2,000,000 points,
full-resolution depth maps. Peak MLX memory 4.6 GB; no swap growth. Each frame's four crops share its camera, so this checks
numerics and memory, not reconstruction accuracy at 32 views.

## Decisions

- Op: model-local `reconstruct` (`ops/reconstruct.*.json`), not added to the geometry kind, which keeps the shared kind
  files and the signed kind inventory untouched; another multi-view model can promote it to the kind later.
- Cameras come from the camera head (`cameras_from_pose_enc`, as upstream's exports); the ray-fit cameras of the
  benchmark protocol are not ported.
- FP16 only: the 16-bit weights are 0.23 GB.

## Not done

Streaming video, `add_views` / continuing a saved solve, relocalisation, ray-to-camera fitting, sky mask, HTML viewer.
No speed numbers (the Mac was in use).
