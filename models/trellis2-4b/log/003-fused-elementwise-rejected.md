+++
hypothesis = "The flow blocks' float32 element-wise chains (layer norms with modulation, q/k normalisation, RoPE, tanh GELU, gated residuals), compiled into single MLX graphs, would shorten the shape and texture flows."
change = "Lab branch night1110/speed: a process-wide TrellisFastPath switch with compiled graphs of the stock expressions, admitted by a FastPathGate check (one sparse-structure flow velocity, stock against fast). Reverted; not in the tree."
measurement = "M5 Max, 9 Nov 2026 evening, busy Mac (other lanes on the GPU): quick check, not the controlled protocol. Lab probe per fused stage on real FP16 weights; two image_to_3d requests per arm on a 768 px RGBA test object, default settings."
verdict = "rejected"
numbers = { stock_shape_hr_s = 52.7, fast_shape_hr_s = 51.5, stock_texture_s = 42.7, fast_texture_s = 43.2, qk_norm_compiled_relative_rms = 6.8e-3, other_stages_relative_rms = 0.0 }
links = ["../README.md"]
+++

Compiling the q/k normalisation changed its float32 rounding and moved the probe velocity by 6.8e-3 relative RMS over
30 blocks; the gate rejected it (FP16 bound 5e-3) and the path served stock, as designed. Without that stage the path was
bit-identical, but the flows did not get faster: they are bound by attention and matmuls, not by the element-wise
chains. Stock MLX stays the only path.
