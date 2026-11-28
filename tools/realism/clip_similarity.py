"""Find duplicate / sub-clip / mirrored / near-variant Studio33 clips from converted joint tracks.

usage: python -I clip_similarity.py <repo> <converted_dir> <out_json>
"""
import glob, json, os, re, sys
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree

repo, src, out_path = sys.argv[1:4]
sys.path.insert(0, repo)
from hoopsim.core.skeleton import J  # noqa: E402

KEEP = ["pelvis", "neck", "head_top", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
        "l_knee", "r_knee", "l_ankle", "r_ankle", "l_toe", "r_toe"]
IDX = [J[n] for n in KEEP]
MIRROR = [KEEP.index(n.replace("l_", "#").replace("r_", "l_").replace("#", "r_")) for n in KEEP]
NJ = len(KEEP)


def frame_desc(jt):
    """Per-frame pose: joints relative to pelvis (xy) / floor (z), rotated so the hip line points +y."""
    p = jt[:, IDX].astype(float)
    side = p[:, KEEP.index("l_shoulder")] * 0 + (jt[:, J["l_hip"]] - jt[:, J["r_hip"]])
    a = np.arctan2(side[:, 1], side[:, 0]) - np.pi / 2
    c, s = np.cos(-a), np.sin(-a)
    rel = p - np.concatenate([jt[:, J["pelvis"], None, :2], np.zeros((len(p), 1, 1))], -1)
    x = c[:, None] * rel[..., 0] - s[:, None] * rel[..., 1]
    y = s[:, None] * rel[..., 0] + c[:, None] * rel[..., 1]
    z = rel[..., 2] - jt[:, [J["l_toe"], J["r_toe"], J["l_heel"], J["r_heel"]], 2].min()
    return np.stack([x, y, z], -1)  # [T, NJ, 3]


names, descs, lens, dyn = [], [], [], []
for f in sorted(glob.glob(os.path.join(src, "*.npz"))):
    jt = np.load(f)["joints"]
    d = frame_desc(jt)
    names.append(os.path.basename(f)[:-4]); descs.append(d); lens.append(len(d))
    dyn.append(float(np.linalg.norm(np.diff(d, axis=0), axis=-1).mean()) if len(d) > 1 else 0.0)
N = len(names)
mirror_descs = [d[:, MIRROR] * np.array([1, -1, 1]) for d in descs]
print(f"{N} clips, {sum(lens)} frames")

# frames that are near-neutral standing poses match everything: mark them so they don't count as evidence
allf = np.concatenate([d.reshape(len(d), -1) for d in descs])
owner = np.concatenate([np.full(n, i) for i, n in enumerate(lens)])
fidx = np.concatenate([np.arange(n) for n in lens])
tree = cKDTree(allf)


def overlaps(query_descs, tol):
    """For each clip i (queried with query_descs[i]) and other clip j: fraction of i's frames that have a match in j
    within tol (RMS per joint, metres) at a consistent time offset."""
    r = tol * np.sqrt(NJ)
    res = defaultdict(dict)
    for i, q in enumerate(query_descs):
        hits = tree.query_ball_point(q.reshape(len(q), -1), r)
        per = defaultdict(list)  # j -> list of (frame_i, frame_j)
        for fi, h in enumerate(hits):
            seen = set()
            for k in h:
                j = int(owner[k])
                if j == i and query_descs is descs:
                    continue
                per[j].append((fi, int(fidx[k]))); seen.add(j)
        for j, pairs in per.items():
            pr = np.array(pairs)
            off = pr[:, 1] - pr[:, 0]
            vals, cnt = np.unique(off, return_counts=True)
            # dominant offset +-2 frames (allows tiny retimes); count distinct i-frames
            best = vals[np.argmax(cnt)]
            good = np.unique(pr[np.abs(off - best) <= 2, 0])
            frac = len(good) / len(q)
            if frac >= 0.5:
                res[i][j] = (round(frac, 3), int(best))
    return res


TOL_SAME, TOL_NEAR = 0.015, 0.05  # 1.5 cm vs 5 cm RMS per joint
same = overlaps(descs, TOL_SAME)
near = overlaps(descs, TOL_NEAR)
mir = overlaps(mirror_descs, TOL_SAME)
mir_near = overlaps(mirror_descs, TOL_NEAR)

json.dump(dict(names=names, lens=lens, dyn=dyn,
               same={i: v for i, v in same.items()}, near={i: v for i, v in near.items()},
               mir={i: v for i, v in mir.items()}, mir_near={i: v for i, v in mir_near.items()}),
          open(out_path, "w"))
print("saved", out_path)
