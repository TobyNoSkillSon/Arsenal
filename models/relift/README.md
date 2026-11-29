# ReLift

Turns a video into the 3D path of points of its first frame, frame by frame, including the stretches where a point is
hidden. ReLift (Singer, Khriesh, Rotstein, Kasten and Litany; Technion and NVIDIA; arXiv 2610.42136, 2026) lifts a dense
2D tracker's tracks along the camera rays of a video depth model and repairs the lifted paths with a small transformer,
the corrector (19.1M parameters, 8 blocks of attention along time and across tracks). One corrector serves any tracker
and depth model; Arsenal pairs it with AllTracker for the 2D tracks and Solv3R for depth and cameras.

`track_points_3d` takes `video`, `start_frame` (0), `frame_step` (1), `max_frames` (48; 3 to 84, the corrector's training
window), and either `points` (up to 16,384, as fractions of the first frame) or a grid (`grid_step`, grown until
`max_points`, 4096, fits). Outputs:

- `tracks` (`tracks.safetensors`), for N points and T frames: `points_3d` [N, T, 3] float32, the repaired trajectory in
  the first frame's camera (OpenCV axes: x right, y down, z forward) at relative scale; `raw_3d` [N, T, 3] FP16, the plain
  lift with hidden stretches interpolated, for comparison; `points_2d` [N, T, 2] the tracker's positions and `query` [N, 2]
  the first-frame pixels, in video pixels; `visibility` [N, T] the tracker's visibility and `visible` [N, T] (1 where the
  tracker saw the point, 0 where ReLift filled it in); `camera_poses` [T, 4, 4] (first camera to each frame's camera),
  `intrinsics` [T, 3, 3] in video pixels and `times` [T] in seconds. Under 56 MiB, so it also fits an inline reply.
- `preview` (`preview.mp4`, unless `preview` is false): every frame, dimmed, with up to 600 of the repaired points
  projected by that frame's camera; a dot where the tracker saw the point, a ring where it was filled in; the colour is
  the point's place in the first frame.
- `frames`, `points`, `frame_indices`, `video_size`, `grid_size`, `fps`, `depth_scale` (the first frame's median depth;
  the corrector works in tenths of it), `observed_fraction`, `invalid_points` and `solver_calls` (per Solv3R window).

Rotated videos (90, 180, 270 degrees) are turned upright first; mirrored ones are refused.

## Pipeline and precision

1. Frames are resized as Solv3R reads them: long side 504, sides multiples of 14, antialiased bilinear.
2. Solv3R solves depth and a camera (pose and lens) for every frame, adaptively (stop when one call changes the state by
   less than 2 %). Clips over 32 frames are solved in windows of up to 32 frames that all begin with the first frame,
   so every window's world is the first camera; each later window is scaled to the first by the median depth of the
   first frame, which both see. Depth is each pixel's point measured along its camera's axis.
3. AllTracker (`Net(16)`, 4 refinement steps) tracks every pixel of the first frame on the same frames, through windows
   of 16 frames at stride 8, each window starting from the previous one's flows.
4. Each query point is lifted along its ray at the depth under its tracked pixel; cells the tracker does not see
   (visibility 0.85 or less) are interpolated, and the corrector repairs every trajectory in random groups of 1024
   points, 8 groups a pass, in units of the first frame's median depth.

All three networks run FP16: the FP32 releases are cast once at Get. AllTracker's flows, visibility logits,
correlation lookups and upsampling stay float32, as under the makers' autocast; the lift and the corrector's inputs
are computed on the CPU in float32. int8 and int4 are not offered (16-bit weights together are about 0.3 GB).

## How it differs from the paper

The paper's best open configuration uses Depth Anything 3 nested giant (DA3NESTED-GIANT-LARGE-1.1, CC BY-NC 4.0) for
depth and cameras of all frames at once. Arsenal uses Solv3R, which solves at most 32 frames at a time; longer clips are
joined through the shared first frame as above. Solv3R predicts the field of view along each image axis separately, so
the two focal lengths can differ. The corrector, AllTracker and the lift are the makers'. VGGT-Omega, CoWTracker and 4RC
(the paper's other front ends) are non-commercial and not used. The makers shuffle points into groups with a seeded
CUDA generator; Arsenal uses its own seeded shuffle, so groups differ (each is still a random scatter over the scene).

## Sources and licences

- Corrector: ReLift3D/ReLift v1.0 `released_checkpoint.pt` (76.6 MB, FP32, MIT). Code: ReLift3D/ReLift@98b04254 (MIT).
  The checkpoint is published only as a GitHub release; Get fetches it from that pinned URL and checks its sha256 and size.
- 2D tracker: `aharley/alltracker@c8ba3122`, `alltracker.pth` (66 MB, FP32, MIT). Code: aharley/alltracker@c1ed462b, the
  commit ReLift pins (MIT).
- Depth and cameras: `jgkwak/solv3r@c95998a2`, `solv3r.safetensors` (469 MB, FP32), run by Arsenal's Solv3R port. NVIDIA
  License: non-commercial, research or evaluation use only. This makes ReLift non-commercial as a whole in Arsenal.
- Ported by hand to MLX Swift in the Geometry worker (`Workers/Geometry/Sources/MLXReLift`, adapter
  `GeometryWorker/ReLiftAdapter.swift`, front end `GeometryWorker/ReLiftGeometry.swift`); see `MLXReLift/PORTED-FROM.md`.

## Checks

Per-component parity with the makers' PyTorch code on MPS under FP16 autocast, and one 48-frame run: `log/001-port.md`.
Weight-free: `ReLiftTests` (both checkpoint inventories against the graphs' shapes; the lift and the corrector's inputs
against the makers' code on CPU fixtures; windows, padding, pooling bins, grouping, requests, orientation, Solv3R
windows). Heavy and weight-gated: `ReLiftParityTests` and one end-to-end run, `ReLiftEndToEndTests`.

## Not ported

CoWTracker, VGGT-Omega and 4RC front ends (non-commercial), the CoWTracker visibility remap, training and the WorldTrack
evaluation. Points are tracked from the first frame only (as the release does). Depth Anything 3 Small was tried as a
commercial front end and dropped: Arsenal's MLX path recovers wrong cameras from its ray maps (log/001-port.md).
