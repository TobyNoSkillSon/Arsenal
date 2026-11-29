+++
hypothesis = "Queueing the 5 Hz planner's next forward pass on the sampled token (still on the GPU) before the host reads it back and steps the metadata constraint would overlap host work with the forward pass and shorten planning."
change = "Lab branch night1110/speed: Planner.pipelined (asyncEval of the next pass, EOS leaves one unused pass), admitted by an exact check (24 seeded tokens with guidance must match stock). Reverted; not in the tree."
measurement = "M5 Max, 9 Nov 2026 evening, busy Mac: quick check, not the controlled protocol. 30 s instrumental text2music, seed 5, two requests per arm, two rounds, worker over the wire with an isolated support directory."
verdict = "rejected"
numbers = { stock_planning_s = [10.8, 9.6, 12.3], pipelined_planning_s = [45.6, 50.0, 43.4], stock_codes_s = [2.9, 2.9], pipelined_codes_s = [2.5, 2.4], output_identical = true }
links = ["../README.md"]
+++

The pipelined planner produced byte-identical audio (same tokens), and the codes phase was slightly faster, but the
reasoning phase ran about four times slower; the cause was not isolated in the time box. The codes-phase gain (about
0.4 s of a 13 s request) is within the run-to-run noise, so nothing was kept.
