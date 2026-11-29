# Solv3R

Turns photos or video frames of one scene into a camera for every view (position, orientation and lens), a depth map
and confidence per view, and one coloured point cloud, all in the frame of the first view and at relative scale.
Solv3R (Kwak, Tagliasacchi, Kagami, Ono and Yi; UBC, Wayve, Sony; arXiv 2611.02857, Nov 2026) applies one small
transformer block over and over, like the iterations of a classical solver; the block has no step index, so the solve
stops when the state stops changing.

`reconstruct` takes `images` (2 to 64, in capture order; the first defines the world frame), `mode` (`adaptive`, the
default: stop when one call changes the state by less than `tolerance`, 0.02, after 4 to `max_calls`, 64, calls, the
paper's adaptive mode; `fixed`: exactly `calls`, 16 by default, DéjàView's budget), `keep` (0.5: the most confident half
of each view's pixels enter the point cloud), `max_points` (2,000,000) and `depth_maps` (true). Outputs:

- `scene` (`scene.ply`): binary little-endian PLY with float x, y, z and uchar red, green, blue, as upstream's
  `write_ply`. Points are each pixel's ray origin plus direction times depth; a pixel with non-finite or non-positive
  depth, non-finite confidence or a non-finite point is left out (`invalid_pixels`). All files stay under 60 MiB, so
  they also fit a response that carries them inline (64 MiB): the cloud comes first, thinned evenly to `max_points`
  and given at least half the budget when depth maps are on; the depth maps take the rest, at every pixel or, when
  that does not fit, every second (third, …) row and column (`depth_stride`). With the defaults, 32 views keep
  2 million points and full-resolution maps; 64 views keep 2 million points and maps at every second pixel.
- `cameras` (`cameras.json`): per view its name, original image size, `c2w` (4 x 4 camera to world, OpenCV axes: x right,
  y down, z forward) and `K` (3 x 3 intrinsics in pixels at `model_size`, principal point at the centre), from the camera
  head's pose encoding as upstream's `cameras_from_pose_enc`.
- `view-N` (`view-N.safetensors`): `depth` and `confidence` (at least 1; the confidence exponent is capped at 15 like
  the depth exponent), FP16 (values above 65,504 clipped), at `model_size` or every `depth_stride`-th pixel.
- `calls`, `converged`, `last_change`, `points`, `confident_points`, `model_size` and `views` (the same cameras).

Images are read upright (EXIF orientation), resized with PyTorch's antialiased bilinear so the long side is 504 px and
both sides are multiples of 14, without cropping; every view takes the first view's size, as upstream's `load_images`,
and views with another aspect ratio are listed in `stretched`.

## Network and precision

DINOv2 ViT-B/14 with four registers encodes each view into 768-wide patch tokens (frozen, from NVIDIA's DVLT). Each view's
state is [camera token, 4 registers, patches]; view 0 takes the reference camera token. One solver call injects the
encodings again (affine-free LayerNorm and a linear), runs a gated attention block within each view (2D RoPE, QK-norm)
and one across all tokens of all views (MLX's fused attention, which never builds the full attention matrix), and
rescales the whole state to a learned RMS with one scalar. The heads are DVLT's: a MoGe-style convolutional depth head
(log depth and log confidence), a linear pixel-shuffle ray head and an MLP camera head on the ray head's camera token.

The FP32 checkpoint (469 MB) is cast once to FP16 at Get (0.23 GB). Everything runs in FP16 in the Geometry worker
(`Workers/Geometry/Sources/MLXSolv3R`); the state RMS, the stopping criterion, GroupNorm statistics and the small final
layers (the ray head's linear, the depth head's resize and output convolutions, the camera head's last linear) compute
in float32, where upstream turns autocast off. int8 and int4 are not offered (16-bit weights under 1 GB).

## Sources and licences

- Weights: `jgkwak/solv3r@c95998a2`, `solv3r.safetensors` (FP32). NVIDIA License: non-commercial, research or evaluation
  use only, inherited from NVIDIA's DVLT; redistribution carries the licence. It blocks commercial use and any
  commercial distribution of Arsenal with this model.
- Code: `ubc-vision/solv3r@ef8da34` (Apache-2.0), ported by hand to MLX Swift; see
  `Workers/Geometry/Sources/MLXSolv3R/PORTED-FROM.md`. DINOv2's blocks, RoPE and patch embedding are reused from the
  Depth Anything 3 port (MLXDA3).

## Checks

Per-component parity with the maker's PyTorch code, run on MPS in BF16, on four views of the maker's `desk` example:
`log/001-port.md`. Weight-free: `Solv3RTests` (the full checkpoint inventory against the graph's shapes, PyTorch's resize
weights, pose-encoding conversion, export helpers, request limits; heavy: EXIF orientation and the whole adapter at
miniature size with random weights). Heavy and weight-gated: `Solv3RParityTests`.

## Not ported

Streaming video (`streaming.py`: anchors, memory frames and a key/value cache of held views), adding views to a saved
solve (`add_views`), relocalisation against a saved map, fitting cameras to the predicted rays (`cameras_from_rays`, the
benchmark protocol), the ONNX sky mask and the HTML viewer.
