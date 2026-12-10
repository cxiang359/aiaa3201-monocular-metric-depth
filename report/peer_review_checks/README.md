# Peer review checks (2026-11-24)

Extra experiments run to answer the peer-review questions on our midterm video. Not part of the main pipeline; nothing in `part2/` or `part3/` was changed.

Run on cv-a6000 (RTX A6000, shared) from a separate scratch copy (`~/p3_qa_scratch`) with the same inputs as the repo (`results/raw/{davis_frames,part1b_da2,part2b_vda,p3_a_A2,p3_a_A3}`, identical sha256). Scripts import `part3/common.py`, `part3/improve_a/run_a.py` and `part2/video_depth/temporal_eval.py` unchanged.

| Script | Question | What it does | Result file |
| --- | --- | --- | --- |
| `flows_gpu.py` | all | Farnebäck, RAFT-large and OpenCV DIS adjacent flows | (flows not copied, 250 MB each) |
| `grid_holdout.py` | Q5, Q3 | Fit the A2 scale field at 1×1 … 24×40 on Farnebäck pairs (k = 1, 5) from the train squares of an 8×8 px checkerboard; score on train vs held-out squares, Farnebäck vs RAFT vs DIS, k = 1, 5, 10, 20. Same grids fitted to VDA-S as a control | `grid_holdout.json`, `.log` |
| `q2_norm.py` | Q2 | Adjacent error of DA V2, A2, A3, VDA under four normalization rules and a unit-free relative error | `q2_norm.json`, `.log` |
| `q6_scale_only.py` | Q6 | Refit A2 (6×10) with the shift β frozen at 0; `temporal_eval.py` on Farnebäck + RAFT | `q6.log`, `q6_eval/temporal_eval.md` |
| `q1_inject.py` | Q1 | Multiply DA V2 by a known scale ramp (slow / fast), refit A2, measure how much of the ramp survives | `q1_inject.json`, `.log` |
| `q1_highpass.py` | Q1 | Planned fix: keep only the temporally high-pass part of the correction (G minus its W-frame moving average); ramp retention + `temporal_eval.py` (Farnebäck) | `q1_highpass.json`, `hp_eval/temporal_eval.md` |
| `q9_timing.py` | Q9 | Fresh end-to-end run of `run_a.py` (flow not cached), wall time and peak GPU memory | `q9_timing.log` |

Notes: the rows "no shift" and "hp W15 no shift" in `hp_eval` drop β after fitting it, which is not a valid scale-only method; use `q6_eval` for the scale-only refit. The GPU was shared with other jobs, so solve times are slower than the 11/14 run.
