"""Q9: end-to-end cost of improvement A on top of DA V2 outputs: flow + pairs + A1/A2 solve + A3 fusion, peak GPU memory."""
import sys, time, runpy, torch, os
sys.argv = ["run_a.py", "--raw_out", "q5/rerun_raw", "--out", "q5/rerun_fig"]
sys.path.insert(0, "part3"); sys.path.insert(0, "part3/improve_a")
if os.path.exists("results/raw/p3_flows_farneback.npz"): os.remove("results/raw/p3_flows_farneback.npz")  # force a fresh flow computation
torch.cuda.reset_peak_memory_stats()
t = time.time()
runpy.run_path("part3/improve_a/run_a.py", run_name="__main__")
print("TOTAL_WALL_S", time.time() - t, "PEAK_GPU_MB", torch.cuda.max_memory_allocated() / 2**20)
