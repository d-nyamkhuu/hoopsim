"""Joint-consistency audit of posed rigs (from export_bones.py).
For each natural parent->child joint: where the child head sits vs where the parent's rigid (+y stretch) motion
carries the rest child head (gap, cm, in parent posed frame: x=side, y=along bone, z=bone normal),
child stretch, and child twist about its own axis relative to the parent (deg)."""
import sys
import numpy as np
from scipy.spatial.transform import Rotation

d = np.load(sys.argv[1])
PAR = {"spine_01": "pelvis", "spine_02": "spine_01", "spine_03": "spine_02", "neck_01": "spine_03", "head": "neck_01",
       "clavicle_l": "spine_03", "clavicle_r": "spine_03", "upperarm_l": "clavicle_l", "upperarm_r": "clavicle_r",
       "lowerarm_l": "upperarm_l", "lowerarm_r": "upperarm_r", "hand_l": "lowerarm_l", "hand_r": "lowerarm_r",
       "thigh_l": "pelvis", "thigh_r": "pelvis", "calf_l": "thigh_l", "calf_r": "thigh_r",
       "foot_l": "calf_l", "foot_r": "calf_r", "ball_l": "foot_l", "ball_r": "foot_r"}
EXTRA = {"upperarm_l@": "spine_03", "upperarm_r@": "spine_03", "neck_01@": "spine_02"}  # skip-a-bone rows
PAR.update(EXTRA)
rows = {c: [] for c in PAR}
for pid in d["pids"]:
    names = list(d[f"p{pid}_names"]); ix = {n: i for i, n in enumerate(names)}
    Mr = d[f"p{pid}_rest"]
    for f in d["frames"]:
        Mp = d[f"p{pid}_f{f}"]
        for c, p in PAR.items():
            cb = c.rstrip("@")
            P, C, Pr, Cr = Mp[ix[p]], Mp[ix[cb]], Mr[ix[p]], Mr[ix[cb]]
            pred = (P @ np.linalg.inv(Pr) @ np.r_[Cr[:3, 3], 1])[:3]
            gap = C[:3, 3] - pred
            RP = P[:3, :3] / np.linalg.norm(P[:3, :3], axis=0); RC = C[:3, :3] / np.linalg.norm(C[:3, :3], axis=0)
            g_loc = RP.T @ gap
            # child rotation relative to parent, both relative to rest, expressed in the child's rest frame
            D = Cr[:3, :3].T @ Pr[:3, :3] @ RP.T @ RC
            y = np.array([0, 1.0, 0]); dy = D @ y
            ax = np.cross(y, dy); s = np.linalg.norm(ax)
            sw = Rotation.from_rotvec(ax / s * np.arctan2(s, dy @ y)).as_matrix() if s > 1e-8 else np.eye(3)
            tw = Rotation.from_matrix(sw.T @ D).as_rotvec()[1]
            bend = np.degrees(np.arctan2(s, dy @ y))
            rows[c].append((pid, f, *g_loc * 100, np.linalg.norm(gap) * 100, np.linalg.norm(C[:3, 1]), np.degrees(tw), bend))
print(f"{'joint':24s} {'gap cm mean / p95 / max':>24s}  {'mean gap xyz (cm)':>22s}  {'stretch min-max':>15s}  {'twist p5..p95 (deg)':>20s}  {'bend p95':>8s}")
for c, r in rows.items():
    r = np.array(r)
    g = r[:, 5]
    print(f"{PAR[c] + ' -> ' + c:24s} {g.mean():7.2f} / {np.percentile(g, 95):6.2f} / {g.max():6.2f}  "
          f"{r[:, 2].mean():+6.2f} {r[:, 3].mean():+6.2f} {r[:, 4].mean():+6.2f}  {r[:, 6].min():6.3f}-{r[:, 6].max():5.3f}  "
          f"{np.percentile(r[:, 7], 5):+8.1f} .. {np.percentile(r[:, 7], 95):+6.1f}  {np.percentile(r[:, 8], 95):7.1f}")
np.save(sys.argv[1].replace(".npz", "_audit.npy"), {c: np.array(r) for c, r in rows.items()}, allow_pickle=True)
