+++
hypothesis = "One stage of MoGe-3 would dominate a request and be worth an optimized path."
change = "None kept: temporary stage timers in a lab build only."
measurement = "M5 Max, 9 Nov 2026 evening, busy Mac: quick check. estimate_depth on a 1280 x 960 test image, three requests, lab timers that end on MLX.eval barriers."
verdict = "inconclusive"
numbers = { encoder_s = [0.14, 0.43], neck_s = 0.2, points_head_s = 0.13, refine_step_s = [0.7, 2.3], refine_steps = 3, slowest_single_sparse_op_s = 0.15 }
links = ["../README.md"]
+++

The three sparse refinement steps take about 70 % of a request, but their time is spread over about forty
neighbour-map builds and sparse convolutions of 0.02 to 0.15 s each; no single site would repay a fused kernel. The ViT
encoder is 0.15 to 0.4 s. Timings varied by 2x with other GPU work on the Mac, so this is a profile, not a measurement.
