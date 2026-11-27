"""Extra gates for the mocap integration (run from the tree root):
  python tools/mocap_gates.py dump <out.npz>     joints + events of the 4 reference sims
  python tools/mocap_gates.py cmp <a.npz> <b.npz>
  python tools/mocap_gates.py gates              bone-length std, NaNs, wrist pops, arm-leg lag
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hoopsim.sim.runner import simulate  # noqa: E402
from hoopsim.core.skeleton import J  # noqa: E402

STARTS = ["halfcourt", "transition", "inbound", "jump_ball"]


def sims(dur=10.0):
    out = []
    for seed in range(4):
        r = simulate(duration=dur, fps=30, seed=seed, start=STARTS[seed], pace=1.5)
        jt = np.stack([f["joints"] for f in r["frames"]])
        cut = np.array([f.get("cut", False) for f in r["frames"]])
        ball = np.stack([f["ball_pos"] for f in r["frames"]])
        yaw = np.stack([f["yaw"] for f in r["frames"]])
        vel = np.stack([f["vel"] for f in r["frames"]])
        ev = [f"{e['t']:.4f}|{e['type']}|{e.get('player')}|{e.get('team')}" for e in r["events"]]
        bs = np.array([f["ball_state"] for f in r["frames"]])
        out.append(dict(jt=jt, cut=cut, ball=ball, ev=ev, yaw=yaw, vel=vel, bs=bs))
    return out


def local(jt):
    pel = jt[:, :, J["pelvis"]]
    lv = jt[:, :, J["l_hip"]] - jt[:, :, J["r_hip"]]
    lv[..., 2] = 0
    lv /= np.maximum(np.linalg.norm(lv, axis=-1, keepdims=True), 1e-9)
    fw = np.stack([lv[..., 1], -lv[..., 0], np.zeros_like(lv[..., 0])], -1)
    d = jt - pel[:, :, None]
    return np.stack([(d * fw[:, :, None]).sum(-1), (d * lv[:, :, None]).sum(-1), d[..., 2]], -1)


def gates():
    t0 = time.time()
    S = sims()
    print(f"4 sims in {time.time() - t0:.1f} s")
    worst = {}
    pops = 0
    lags = []
    nan = False
    for s in S:
        jt = s["jt"]
        nan |= not np.isfinite(jt).all()
        for nm, a, b in (("upper_arm", "shoulder", "elbow"), ("forearm", "elbow", "wrist"), ("thigh", "hip", "knee"),
                         ("shank", "knee", "ankle")):
            for sd in "lr":
                L = np.linalg.norm(jt[:, :, J[f"{sd}_{a}"]] - jt[:, :, J[f"{sd}_{b}"]], axis=-1)
                worst[nm] = max(worst.get(nm, 0), float((L.std(0) / L.mean(0)).max()))
        Lc = local(jt)
        ok = ~s["cut"][1:]
        for w in ("l_wrist", "r_wrist"):
            v = np.linalg.norm(Lc[1:, :, J[w]] - Lc[:-1, :, J[w]], axis=-1) * 30
            pops += int((v[ok] > 8.0).sum())
        # arm-leg coordination while running forwards: wrist fore-aft vs the opposite ankle fore-aft
        sp = np.linalg.norm(s["vel"], axis=-1)
        fwd = np.stack([np.cos(s["yaw"]), np.sin(s["yaw"])], -1)
        fs = (s["vel"] * fwd).sum(-1)
        run = (sp > 3.0) & (fs > 0.85 * sp)
        T, P = run.shape
        for p in range(P):
            k = 0
            while k < T:
                if not run[k, p]:
                    k += 1
                    continue
                e = k
                while e < T and run[e, p]:
                    e += 1
                if e - k >= 30:
                    for wn, an in (("l_wrist", "r_ankle"), ("r_wrist", "l_ankle")):
                        a = Lc[k:e, p, J[wn], 0] - Lc[k:e, p, J[wn[0] + "_shoulder"], 0]
                        b = Lc[k:e, p, J[an], 0]
                        a = a - a.mean(); b = b - b.mean()
                        if a.std() < 0.01 or b.std() < 0.02:
                            continue
                        best = max(range(-8, 9), key=lambda L_: np.corrcoef(a[max(L_, 0):len(a) + min(L_, 0)],
                                                                             b[max(-L_, 0):len(b) + min(-L_, 0)])[0, 1])
                        c = np.corrcoef(a[max(best, 0):len(a) + min(best, 0)], b[max(-best, 0):len(b) + min(-best, 0)])[0, 1]
                        c0 = np.corrcoef(a, b)[0, 1]
                        lags.append((best, c, c0, a.std()))
                k = e
    lg = np.array(lags) if lags else np.zeros((0, 4))
    print("nan:", nan)
    print("bone length rel std (max over people):", {k: f"{v:.2e}" for k, v in worst.items()})
    print("wrist pops (>8 m/s body-relative, non-cut):", pops)
    if len(lg):
        print(f"arm-leg (wrist fore-aft vs opposite ankle, running > 3 m/s, free+bound arms): segments={len(lg)} "
              f"median lag={np.median(lg[:, 0]):+.1f} frames (positive = wrist lags ankle), mean lag={lg[:, 0].mean():+.2f}, "
              f"corr at best lag median={np.median(lg[:, 1]):.2f}, corr at zero lag median={np.median(lg[:, 2]):.2f}, "
              f"wrist fore-aft std median={np.median(lg[:, 3]):.3f} m")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "dump":
        S = sims()
        np.savez_compressed(sys.argv[2], **{f"jt{i}": s["jt"] for i, s in enumerate(S)},
                            **{f"ball{i}": s["ball"] for i, s in enumerate(S)},
                            **{f"ev{i}": np.array(s["ev"]) for i, s in enumerate(S)},
                            **{f"bs{i}": s["bs"] for i, s in enumerate(S)})
    elif cmd == "cmp":
        a, b = np.load(sys.argv[2]), np.load(sys.argv[3])
        for i in range(4):
            same_ev = list(a[f"ev{i}"]) == list(b[f"ev{i}"])
            print(i, "joints identical:", np.array_equal(a[f"jt{i}"], b[f"jt{i}"]), "max |d|:",
                  float(np.abs(a[f"jt{i}"] - b[f"jt{i}"]).max()), "ball identical:", np.array_equal(a[f"ball{i}"], b[f"ball{i}"]),
                  "ball max |d|:", float(np.abs(a[f"ball{i}"] - b[f"ball{i}"]).max()), "events identical:", same_ev,
                  len(a[f"ev{i}"]), len(b[f"ev{i}"]))
            if f"bs{i}" in a and f"bs{i}" in b:
                # release instants: last frame the ball is in the hands and the first frame of its flight
                sa = a[f"bs{i}"]
                rel = [k for k in range(1, len(sa)) if sa[k] == "flight" and sa[k - 1] in ("held", "dribble")]
                d = np.linalg.norm(a[f"ball{i}"] - b[f"ball{i}"], axis=-1)
                fl = sa == "flight"
                print("   releases:", len(rel), "max ball |d| at first flight frame: %.4f m" % max([d[k] for k in rel] or [0]),
                      "at last held frame: %.4f m" % max([d[k - 1] for k in rel] or [0]),
                      "max over all flight frames: %.4f m" % (d[fl].max() if fl.any() else 0),
                      "ball states identical:", bool(np.array_equal(sa, b[f"bs{i}"])))
    else:
        gates()
