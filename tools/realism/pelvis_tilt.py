"""Measure pelvis / chest pitch of rendered bodies vs their rest model (from export_bodies.py output).
pitch > 0 = tipped forward (front down), < 0 = tipped back, in the body's own sagittal plane; rest = 0.
usage: python pelvis_tilt.py <repo> <clip> <bodies.npz> [<bodies.npz> ...]"""
import json, sys
import numpy as np

repo, clip, files = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.path.insert(0, repo)
from sim2rim.core.skeleton import J  # noqa: E402

g = np.load(f"{clip}/gt.npz"); s = json.load(open(f"{clip}/scene.json"))
pids = [p["pid"] for p in s["people"]]


def kabsch(A, B):
    a, b = A - A.mean(0), B - B.mean(0)
    U, _, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def rot_z(a):
    c, s_ = np.cos(a), np.sin(a)
    return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])


def pitch_of(R_body):
    # rest: character faces -Y, left = +X, up = +Z. Pitch = rotation of the front (-Y) toward -Z about +X.
    f = R_body @ np.array([0, -1.0, 0])
    return np.degrees(np.arctan2(-f[2], np.hypot(f[0], f[1])))


for path in files:
    d = np.load(path); groups = list(d["groups"])
    print(f"== {path.split('/')[-1]}")
    rows = []
    for f in d["frames"]:
        for k, pid in enumerate(pids):
            if f"p{pid}_f{f}" not in d.files:
                continue
            rest, W, pos = d[f"p{pid}_rest"], d[f"p{pid}_w"], d[f"p{pid}_f{f}"]
            jt = g["joints"][f, k].astype(float)
            hip = jt[J["l_hip"]] - jt[J["r_hip"]]
            yaw = np.arctan2(-hip[0], hip[1])          # facing from the hip line
            Ry = rot_z(yaw + np.pi / 2)                # rest facing -Y -> player facing
            out = {}
            for name, cols, thr in (("pelvis", ["pelvis"], 0.5), ("chest", ["spine_03"], 0.9), ("lumbar", ["spine_01"], 0.6)):
                m = W[:, [groups.index(c) for c in cols]].sum(1) > thr
                if m.sum() < 20:
                    continue
                R = kabsch(rest[m], pos[m])
                out[name] = pitch_of(Ry.T @ R)
            tr = jt[J["neck"]] - jt[J["pelvis"]]; fwd = np.array([np.cos(yaw), np.sin(yaw), 0])
            lean = np.degrees(np.arctan2(tr @ fwd, tr[2]))
            rows.append((f, pid, lean, out.get("pelvis", np.nan), out.get("lumbar", np.nan), out.get("chest", np.nan)))
    rows = np.array(rows, float)
    for r in rows:
        print(f"  f{int(r[0]):3d} pid {int(r[1]):2d}  sim trunk lean {r[2]:+5.1f} | rendered pitch: pelvis {r[3]:+5.1f}  lumbar {r[4]:+5.1f}  chest {r[5]:+5.1f}  (pelvis - chest {r[3] - r[5]:+5.1f})")
    print(f"  MEAN  sim lean {np.nanmean(rows[:, 2]):+.1f} | pelvis {np.nanmean(rows[:, 3]):+.1f}  lumbar {np.nanmean(rows[:, 4]):+.1f}  chest {np.nanmean(rows[:, 5]):+.1f}  pelvis-chest {np.nanmean(rows[:, 3] - rows[:, 5]):+.1f}")
