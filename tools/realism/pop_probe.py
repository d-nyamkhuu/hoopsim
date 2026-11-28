"""Count foot pops (a joint moving > 14 m/s relative to the pelvis in one frame) by gait label and airborne state.

    python tools/realism/pop_probe.py [--seeds 16]
"""
import argparse, collections, os, sys
from multiprocessing import get_context
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def job(a):
    start, seed = a
    from hoopsim.sim.runner import simulate
    from hoopsim.core.skeleton import JOINTS
    r = simulate(duration=8, seed=seed, fps=30, start=start)
    fr = r["frames"]
    jt = np.stack([f["joints"] for f in fr]).astype(float)
    cut = np.array([f["cut"] for f in fr])
    loco = np.array([f["loco"] for f in fr]); air = np.stack([f["airborne"] for f in fr])
    v = np.linalg.norm(np.diff(jt - jt[:, :, :1], axis=0), axis=-1) * 30
    spd = np.linalg.norm(np.stack([f["vel"] for f in fr])[..., :2], axis=-1)
    out = []
    for t, p in zip(*np.where((v.max(-1) > 14) & ~cut[1:, None])):
        out.append((str(loco[t + 1, p]), bool(air[t + 1, p] != air[t, p]), JOINTS[int(v[t, p].argmax())].split("_")[-1], round(float(spd[t + 1, p]), 1)))
    return out, int((~cut[1:]).sum()) * jt.shape[1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=16); a = ap.parse_args()
    jobs = [(st, s) for st in ("halfcourt", "transition", "onehand_dunk", "finger_roll") for s in range(a.seeds // 2 if st not in ("halfcourt", "transition") else a.seeds)]
    with get_context("fork").Pool(14) as pool:
        res = pool.map(job, jobs)
    pops = sum((r[0] for r in res), []); n = sum(r[1] for r in res)
    print(f"pops {len(pops)} in {n} player-frames ({len(pops) / n * 1e4:.2f} per 10k)")
    c = collections.Counter((l, tr, j) for l, tr, j, _ in pops)
    for k, m in c.most_common(12):
        sp = [s for l, tr, j, s in pops if (l, tr, j) == k]
        print(f"  {m:4d}  gait {k[0]:9s} takeoff/landing {str(k[1]):5s} joint {k[2]:6s} speed p50 {np.median(sp):.1f} m/s")
