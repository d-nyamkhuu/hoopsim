"""Render-level collision check on posed body meshes (an export_bodies.py dump): vertices of one body part inside
another part's surface, for each player against itself, other players and the ball.

A vertex of one part is inside another part when it lies inside the convex hull of that part's vertices (parts are
vertices grouped by dominant bone; trunk sections, head, thigh, calf, upper arm and forearm are close to convex);
depth = distance to the nearest hull face. Adjacent parts (sharing a joint) are not tested against each other.

usage: python mesh_collisions.py <clip_dir> <bodies.npz> [--min-cm 1.0] [--frames-only] [--json out.json]"""
import argparse
import json
import os

import numpy as np
from scipy.spatial import ConvexHull

GROUPS = {
    "trunk": ("pelvis", "spine_01", "spine_02", "spine_03"),
    "head": ("head", "neck_01"),
    "upperarm": ("upperarm_l", "upperarm_r"), "forearm": ("lowerarm_l", "lowerarm_r"),
    "hand": ("hand_l", "hand_r"),
    "fingers": tuple(f"{f}_0{j}_{s}" for f in ("thumb", "index", "middle", "ring", "pinky") for j in (1, 2, 3) for s in "lr"),
    "thigh": ("thigh_l", "thigh_r"), "calf": ("calf_l", "calf_r"), "foot": ("foot_l", "foot_r", "ball_l", "ball_r"),
}
TARGETS = ("pelvis", "spine_01", "spine_02", "spine_03", "head", "thigh_l", "thigh_r", "calf_l", "calf_r",
           "upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r")
# bones touching at a joint (or the skin around it) never count as colliding
ADJ = {
    "pelvis": ("spine_01", "spine_02", "thigh_l", "thigh_r"), "spine_01": ("pelvis", "spine_02", "spine_03", "thigh_l", "thigh_r"),
    "spine_02": ("pelvis", "spine_01", "spine_03", "clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r"),
    "spine_03": ("spine_01", "spine_02", "neck_01", "clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r", "head"),
    "head": ("neck_01", "spine_03"),
    "thigh_l": ("pelvis", "spine_01", "calf_l", "thigh_r"), "thigh_r": ("pelvis", "spine_01", "calf_r", "thigh_l"),
    "calf_l": ("thigh_l", "foot_l"), "calf_r": ("thigh_r", "foot_r"),
    "upperarm_l": ("clavicle_l", "spine_02", "spine_03", "lowerarm_l"), "upperarm_r": ("clavicle_r", "spine_02", "spine_03", "lowerarm_r"),
    "lowerarm_l": ("upperarm_l", "hand_l"), "lowerarm_r": ("upperarm_r", "hand_r"),
}
def group_of(bone):
    for g, names in GROUPS.items():
        if bone in names:
            return g
    return None


def inside_depth(pts, eq, margin=0.004):
    """Depth (m) of each point inside a convex hull (facet equations [F, 4]); <= 0 outside."""
    return -(pts @ eq[:, :3].T + eq[:, 3]).max(axis=1) - margin


def check(clip, bodies, min_cm=1.0):
    z = np.load(bodies)
    g = np.load(os.path.join(clip, "gt.npz"))
    scene = json.load(open(os.path.join(clip, "scene.json")))
    court = scene.get("court") if isinstance(scene.get("court"), dict) else {}
    R = float(court.get("ball_radius", 0.1194))
    pids = sorted({int(k[1:].split("_")[0]) for k in z.files if k.startswith("p") and k.endswith("_dom")})
    meta = {}
    for pid in pids:
        bones = [str(b) for b in z[f"p{pid}_bones"]]
        pb = [str(b) for b in z[f"p{pid}_posebones"]]
        dom = z[f"p{pid}_dom"]
        meta[pid] = (bones, pb, dom)
    events = []
    for f in z["frames"]:
        f = int(f)
        co = {pid: z[f"p{pid}_f{f}"] for pid in pids}
        nr = {pid: z[f"p{pid}_n{f}"] for pid in pids}
        bp = {pid: z[f"p{pid}_bonepos_f{f}"] for pid in pids}
        pel = {pid: bp[pid][meta[pid][1].index("pelvis"), 0] for pid in pids}
        surfs = {}
        for pid in pids:
            bones, pb, dom = meta[pid]
            for tb in TARGETS:
                if tb in bones and tb in pb:
                    m = dom == bones.index(tb)
                    if m.sum() > 20:
                        surfs[(pid, tb)] = (ConvexHull(co[pid][m]).equations,)
        for pid in pids:
            bones, pb, dom = meta[pid]
            others = [q for q in pids if q != pid and np.linalg.norm(pel[q][:2] - pel[pid][:2]) < 1.6]
            for bi, bn in enumerate(bones):
                gname = group_of(bn)
                if gname is None:
                    continue
                m = dom == bi
                if not m.any():
                    continue
                pts = co[pid][m]
                # ball
                dball = R - np.linalg.norm(pts - g["ball_pos"][f], axis=1)
                if dball.max() * 100 >= min_cm:
                    events.append((f, pid, bn, "ball", -1, float(dball.max())))
                for q in [pid] + others:
                    for tb in TARGETS:
                        if (q, tb) not in surfs or (q == pid and (tb == bn or bn in ADJ.get(tb, ()) or tb in ADJ.get(bn, ()))):
                            continue
                        if q == pid and gname in ("trunk",) and tb.startswith(("pelvis", "spine")):
                            continue
                        dep = inside_depth(pts, *surfs[(q, tb)])
                        if dep.max() * 100 >= min_cm:
                            events.append((f, pid, bn, tb, q, float(dep.max())))
    return events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("bodies")
    ap.add_argument("--min-cm", type=float, default=1.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    ev = check(a.clip, a.bodies, a.min_cm)
    worst = {}
    for f, pid, bn, tb, q, d in ev:
        key = (pid, group_of(bn), "ball" if tb == "ball" else ("self " if q == pid else f"p{q} ") + tb)
        w = worst.setdefault(key, [0.0, []])
        w[0] = max(w[0], d); w[1].append(f)
    for (pid, gname, tgt), (d, frs) in sorted(worst.items(), key=lambda kv: -kv[1][0]):
        frs = sorted(set(frs))
        print(f"p{pid} {gname:8s} in {tgt:22s} max {d*100:5.1f} cm  frames {frs[0]}-{frs[-1]} ({len(frs)})")
    if a.json:
        json.dump(ev, open(a.json, "w"))


if __name__ == "__main__":
    main()
