"""Replace one player's joints in a copied sim2rim clip with an in-place Studio33 cycle along the sim's own path.

usage: python -I inject_clip.py <repo> <src_clip> <dst_clip> <converted.npz> <pid> <f0> <f1> <clip_speed_mps>
"""
import json, shutil, sys
from pathlib import Path
import numpy as np

repo, src, dst, conv, pid, f0, f1, vclip = sys.argv[1:9]
sys.path.insert(0, repo)
from sim2rim.core.skeleton import J  # noqa: E402
from sim2rim.sim.mocap import chest_frame  # noqa: E402

pid, f0, f1, vclip = int(pid), int(f0), int(f1), float(vclip)
src, dst = Path(src), Path(dst)
dst.mkdir(parents=True, exist_ok=True)
shutil.copy(src / "scene.json", dst / "scene.json")
gt = dict(np.load(src / "gt.npz"))
scene = json.loads((src / "scene.json").read_text())

c = np.load(conv)
cj, Hc = c["joints"].astype(float)[:-1], float(c["height"])  # drop duplicate loop frame
n = len(cj)
Hp = float(scene["people"][pid]["height"])
s = Hp / Hc

# clip heading (mean chest-forward over the cycle) and pelvis-centred, floor-anchored local poses
x, _, _ = chest_frame(cj[:, J["l_shoulder"]], cj[:, J["r_shoulder"]])
hc = np.arctan2(x[:, 1].mean(), x[:, 0].mean())
local = cj.copy()
local[:, :, :2] -= cj[:, J["pelvis"], None, :2]
local[:, :, 2] -= cj[:, [J["l_toe"], J["r_toe"], J["l_heel"], J["r_heel"]], 2].min()

phase = 0.0
fps = float(scene["fps"])
for f in range(f0, f1 + 1):
    v = gt["vel"][f, pid]
    sp = float(np.linalg.norm(v))
    hs = np.arctan2(v[1], v[0])
    a = hs - hc
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    i = phase % n
    k0, w = int(i), i - int(i)
    pose = local[k0] * (1 - w) + local[(k0 + 1) % n] * w
    pose = (pose * s) @ R.T
    pose[:, :2] += gt["pos"][f, pid]
    gt["joints"][f, pid] = pose
    gt["yaw"][f, pid] = hs
    gt["airborne"][f, pid] = False
    phase += sp / (vclip * s) * (n / n)  # one clip frame per sim frame at matching (scaled) speed
np.savez_compressed(dst / "gt.npz", **gt)
print(f"injected {Path(conv).stem} into pid {pid} frames {f0}-{f1}; scale {s:.3f}; cycle frames {n}")
