"""Extract footstep contacts (foot, start/end time, position in start frame) from converted clips.

usage: python -I footsteps.py <repo> <clip.npz> [...]
"""
import sys
import numpy as np

repo, clips = sys.argv[1], sys.argv[2:]
sys.path.insert(0, repo)
from sim2rim.core.skeleton import J  # noqa: E402

for path in clips:
    c = np.load(path)
    jt, H, fps = c["joints"].astype(float), float(c["height"]), float(c["fps"])
    floor = jt[:, [J["l_toe"], J["r_toe"], J["l_heel"], J["r_heel"]], 2].min()
    side = jt[0, J["l_hip"], :2] - jt[0, J["r_hip"], :2]
    a = np.arctan2(side[1], side[0]) - np.pi / 2  # heading (forward) at frame 0
    ca, sa = np.cos(-a), np.sin(-a)
    o = jt[0, J["pelvis"], :2]
    to_local = lambda p: np.array([ca * (p[0] - o[0]) - sa * (p[1] - o[1]), sa * (p[0] - o[0]) + ca * (p[1] - o[1])])
    steps = []
    for sd in "lr":
        foot = 0.5 * (jt[:, J[sd + "_toe"]] + jt[:, J[sd + "_heel"]])
        low = np.minimum(jt[:, J[sd + "_toe"], 2], jt[:, J[sd + "_heel"], 2]) - floor < 0.035
        v = np.r_[0, np.linalg.norm(np.diff(foot[:, :2], axis=0), axis=1) * fps]
        con = low & (v < 0.9)
        idx = np.flatnonzero(con)
        if not len(idx):
            continue
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if len(run) >= 2:
                p = to_local(foot[run].mean(0)[:2])
                steps.append((run[0] / fps, run[-1] / fps, sd, p))
    steps.sort(key=lambda s: s[0])
    pel = to_local(jt[-1, J["pelvis"], :2])
    name = path.split("/")[-1][:-4]
    print(f"{name}: {len(jt) / fps:.2f}s, pelvis ends at fwd {pel[0]:+.2f} m, left {pel[1]:+.2f} m")
    for t0, t1, sd, p in steps:
        print(f"   {sd.upper()} foot down {t0:4.2f}-{t1:4.2f}s at fwd {p[0]:+5.2f} m, left {p[1]:+5.2f} m")
