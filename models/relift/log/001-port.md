+++
hypothesis = "ReLift's corrector and AllTracker run in FP16 MLX within FP16 tolerance of the makers' PyTorch code, and with Solv3R as the depth and camera front end a video gives coherent 3D tracks."
change = "Port AllTracker and the ReLift corrector to the Geometry family (MLXReLift), the lift and corrector inputs on the CPU, Solv3R windows as the geometry front end, and expose track_points_3d."
measurement = "Per-component parity on tensors captured from the makers' code on MPS under FP16 autocast; one end-to-end run on 48 frames of ReLift's cartwheel demo; a camera check of Depth Anything 3 Small against its makers' code."
verdict = "kept"
links = ["../README.md"]
numbers = { corrector_u_rel_l2 = 0.0043, corrector_x_rel_l2 = 0.00008, tracker_features_rel_l2 = 0.0073, tracker_corr_rel_l2 = 0.00009, tracker_update_rel_l2 = 0.0015, tracker_window0_flows_rel_l2 = 0.0083, tracker_tracks_rel_l2 = 0.0025, tracker_endpoint_mean_px = 0.0026, tracker_visibility_gate_agreement = 0.99994, e2e_frames = 48, e2e_points = 3948, e2e_seconds_quick = 19.6, e2e_peak_gb = 3.7, e2e_solver_calls = [14, 14], e2e_camera_centre_max = 0.037, e2e_depth_scale = 2.25 }
+++

# 001: Swift MLX port, parity and the geometry front end (8 Nov 2026)

Port of ReLift3D/ReLift@98b04254 (corrector `released_checkpoint.pt`, v1.0 release, 76,634,315 bytes, MD5 644f9f92 as
the makers pin it, sha256 `29b93f32…9e26`, 154 FP32 tensors, 19,145,100 parameters) and AllTracker
(aharley/alltracker@c1ed462b, the commit ReLift pins; weights `aharley/alltracker@c8ba3122` `alltracker.pth`, 66,005,722
bytes, 236 FP32 tensors, 16,479,010 parameters) into the Geometry worker (`Workers/Geometry/Sources/MLXReLift`, adapter
`GeometryWorker/ReLiftAdapter.swift`, front end `GeometryWorker/ReLiftGeometry.swift`).

## Reference

The makers' PyTorch code (torch 2.15, MPS) under `torch.autocast("mps", float16)` with the FP32 releases loaded, which is
the makers' own protocol (ReLift's `correct` runs the corrector under CUDA BF16 autocast; AllTracker's flows and
visibility logits stay float32 under autocast). Capture: `Workers/Geometry/scripts/relift_capture.py`.

- Corrector: 2 batches x 256 synthetic lifted tracks x 48 frames (smooth paths, camera drift, 30 % random occlusion, a
  20-frame occlusion for a quarter of the tracks), through the makers' `interp_init` and `features_clean`; saved the
  token embedding, block 0, the output `u` and the corrected trajectories.
- AllTracker: the first 24 frames of ReLift's `cartwheel.mp4`, resized with OpenCV to 256 x 232 (padded to 256 x 256, so
  the padder runs); 2 windows of 16 at stride 8, 4 iterations; saved the encoder features, the first correlation lookup,
  the first update block output, each window's flows and visibility logits at 1/8, and the final tracks and visibility.
  MPS's adaptive pooling refuses sizes that do not divide (AllTracker pools the target features once past its last
  level), so the reference size was chosen to halve cleanly; the MLX port pools with general adaptive bins.
- Lift and corrector inputs (`build_rays`, `interp_init`, `features_clean`): tiny CPU float32 fixtures checked in as
  `ReLiftFixture.swift` (`Workers/Geometry/scripts/relift_fixture.py`), run by the default suite.

## Parity (MLX FP16 vs reference; relative L2, cosine)

| Component | input | rel L2 | cosine |
|---|---|---|---|
| Corrector token embedding | reference features | 0.00017 | 1.0 |
| Corrector block 0 | reference tokens | 0.00032 | 0.9999998 |
| Corrector output u | reference features | 0.0043 | 0.99999 |
| Corrected trajectories | reference features | 0.00008 | 0.99999994 |
| AllTracker encoder + dot_conv | frames | 0.0073 | 0.99997 |
| Correlation lookup (5 levels, r 4) | reference features | 0.00009 | 1.0 |
| Update block, first iteration | reference features and correlation | 0.0015 | 0.999999 |
| Window 0 flows at 1/8 | frames | 0.0083 | 0.99997 |
| Window 1 flows at 1/8 | frames | 0.0039 | 0.99999 |
| Window 1 visibility logits | frames | 0.0016 | 0.999999 |
| Final tracks (displacements) | frames | 0.0025 | 0.999997 |
| Visibility / confidence | frames | 0.0005 / 0.0002 | 1.0 / 1.0 |

Tracks: mean endpoint difference 0.0026 px, 99th percentile 0.019 px; the 0.85 visibility gate agrees on 99.994 % of
cells. Lift and corrector inputs match the makers' code to float32 rounding (`ReLiftTests`).

## Geometry front end

Depth Anything 3 Small (Apache-2.0) was the first front end: Arsenal's MLX DA3 runs all frames jointly and recovers
cameras from its ray maps (`RayPose`). On the cartwheel clip the cameras were wrong. On the same first 8 frames at
process_res 252 (quick check):

- DA3-SMALL in its makers' code (ByteDance-Seed/Depth-Anything-3@41736238, MPS): camera centres within 0.002 of frame 0
  with both its camera decoder and its ray-pose path, depth median 1.31 to 1.33 in every frame;
- Arsenal's MLX DA3 + RayPose: camera centres 0.55 to 7.5 units from frame 0 (frame 1: 0.55, -0.74, 0.00), so the lifted
  depth median ran 1.33, 1.33, 1.11, 1.19, 1.18, 0.79, 5.84, 1.24 over the 8 frames.
- On 48 frames the MLX ray confidence also overflowed FP16 to infinity and RayPose's SVD aborted the process.

So Arsenal's multi-view DA3 camera path differs from the makers' code (a separate DA3 finding, not fixed here). DA3 was
dropped from ReLift. Solv3R (on main) replaces it: depth and a camera per frame from its camera head; z-depth is each
pixel's point measured along its own camera's axis, so depth and poses agree. Windows of at most 32 frames all start
with frame 0 and are joined by frame 0's median depth.

## End to end (one run, quick check)

48 frames of `cartwheel.mp4` (504 x 896 portrait, grid 280 x 504), the defaults (4096 grid points requested, 3948
tracked), Get's own conversion from the pinned files, M5 Max, 8 Nov, through gpulock while other agents used the Mac
(timing is a quick check, not a benchmark): 19.6 s, peak 3.7 GB, swap unchanged.

- Solv3R: two windows (frames 0-31; 0 and 32-47), 14 solver calls each.
- Cameras: the centre stays within 0.037 of the first camera (depth scale 2.25). Rotation is under 0.8° for the first 20
  frames, then grows smoothly to 7.3° at frame 47, with no step at the window join (2.57° to 2.92°). The video does pan:
  background points shift 90 px (video pixels) sideways by frame 47, about 10° at the predicted focal length.
- Depth median per 8 frames, repaired 2.28 to 2.50, raw lift 2.24 to 2.52; frame-0 points reproject 1.1 px (median)
  from their query pixels.
- 91.1 % of point-frames observed by AllTracker; on those, the repaired path is on average 4.0 % of the depth scale from
  the raw lift (2.8 % at frame 0).
- `preview.mp4` checked by eye at frames 0, 24 and 47: points cover the frame, stay on the lawn, trees and fence and move
  with the pan; points on the child follow the cartwheel, with rings where they are filled in.

## No-weights gate

`scripts/model-check.py smoke --model models/relift --worker arsenal-worker-geometry` with random lab weights: passed,
both fixture operations (tiny 128 x 96, 6-frame video; grid and listed points), 333 half parameters.

## Not verified

The WorldTrack benchmark (APD3D) was not run; quality is judged on one clip by eye and by the checks above. The corrector
was trained with DA3-nested-giant geometry; Solv3R's errors differ. Windows longer than 32 frames are joined only
through frame 0's depth median; a scene whose frame 0 is a poor view of later frames may join less well.
