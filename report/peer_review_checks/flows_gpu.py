import sys, numpy as np, cv2, time
sys.path.insert(0, "part2/video_depth")
from temporal_eval import flows_raft, flows_farneback
rgb = np.load("results/raw/davis_frames/frames.npz")["frames"]
t = time.time(); fw, bw = flows_raft(rgb); np.savez(sys.argv[1] + "/raft.npz", fw=fw, bw=bw); print("raft", time.time() - t)
g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in rgb]
t = time.time(); fw, bw = flows_farneback(g); np.savez(sys.argv[1] + "/farneback.npz", fw=fw, bw=bw); print("farneback", time.time() - t)
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
fw = np.stack([dis.calc(g[i], g[i + 1], None) for i in range(len(g) - 1)]); bw = np.stack([dis.calc(g[i + 1], g[i], None) for i in range(len(g) - 1)])
np.savez(sys.argv[1] + "/dis.npz", fw=fw, bw=bw); print("dis done")
