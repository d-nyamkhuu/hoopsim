"""Studio33 vs sim, every action with clips: wrist positions (body frame, / height, from the pelvis), trunk twist and
lean, sampled over the action phase and compared. Ranks the gaps so key edits go where they matter.

Clip side: candidate clips by name, mirrored to the right hand (the hand with the landmark), cut like
build_s33_actions.py (landmark at the action's release / catch phase, span = duration / RETIME); actions without a
landmark use the whole clip. The medoid clip is kept. Sim side: the scorecard jobs, every player's run of the action
(at least 70% of its duration), mirrored the same way, averaged.

Studio33-derived: output stays in out/_dev (gitignored).
usage: python adopt_survey.py [--only a,b] [--seeds 4] [--out out/_dev/adopt/survey.npz]"""
import argparse
import os
import re
import sys
from multiprocessing import get_context

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
from hoopsim.core.skeleton import J  # noqa: E402
from hoopsim.sim.motion import A  # noqa: E402

CONV = os.path.join(ROOT, "out", "_dev", "studio33", "converted")
RETIME = 1.3
N = 21
# action: (clip regex, landmark: release | pass | reach | high (whole clip, the raised arm mirrored to the right) |
#          None = whole clip, filter)
MAP = {
    "jump_shot": (r"^\d+_Jumpshot(M|C|CC|CA|Pullup)?A?C?\.npz$", "release", None),
    "set_shot": (r"^\d+_Rstajumpshot[A-Z]*\.npz$", "release", None),
    "pump_fake": (r"^\d+_JumpshotMFake[A-Z]*\.npz$", "release", None),
    "layup": (r"^\d+_Layup[CR]A\.npz$", "release", None),
    "reverse_layup": (r"^\d+_LayupRev[CR]A\.npz$", "release", None),
    "euro_step": (r"^\d+_CrossEurostepLayup[A-Z]*\.npz$", "release", None),
    "floater": (r"^\d+_(Long|Short)?N?[Ff]loater[A-Z]*\.npz$", "release", None),
    "hook_shot": (r"^\d+_HookR?A\.npz$", "release", None),
    "dunk": (r"^\d+_Dunk[RC]A?G?\.npz$", "release", "two"),
    "dunk_onehand": (r"^\d+_Dunk[RC]A?G?\.npz$", "release", "one"),
    "tip_in": (r"^\d+_Tipi[a-z]*[A-Z]*\.npz$", "release", None),
    "rebound": (r"^\d+_Rebound_f[A-Z]*\.npz$", "release", None),
    "block": (r"^\d+_Blocking(short|longNear)[A-Z]*\.npz$", "release", None),
    "pass_chest": (r"^\d+_PassChest[A-Z]*\.npz$", "pass", None),
    "pass_overhead": (r"^\d+_PassOver[A-Z]*\.npz$", "pass", None),
    "steal_reach": (r"^\d+_Steal[A-Z]*\.npz$", "reach", None),
    "call_for_ball": (r"^\d+_PassreqFront[A-Z]*\.npz$", None, None),
    "spin_move": (r"^\d+_SpinStepR[A-Z]*\.npz$", None, None),
    "post_up": (r"^\d+_PostBacking[A-Z]?\.npz$", None, None),
    "screen": (r"^\d+_Screeready[A-Z]*\.npz$", None, None),
    "deny": (r"^\d+_(Front)?Deny[A-Z]*\.npz$", "high", None),
    "box_out": (r"^\d+_ReboundAndBoxOut(Front|Hold)[A-Za-z]*\.npz$", None, None),
}
NO_CLIP = ("free_throw", "hesitation", "behind_back", "pass_handoff", "pass_bounce", "pass_skip", "inbound_pass",
           "celebrate", "fist_pump", "clap", "handshake", "idle", "ref_*", "jump_ball", "pickup", "triple_threat")


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def metrics(j, H):
    """[T] dicts: rw, lw [T,3] body frame / H; twist, lean [T] rad."""
    g = lambda n: j[:, J[n]]
    hl = unit((g("l_hip") - g("r_hip")) * [1, 1, 0])
    fwd = np.stack([hl[:, 1], -hl[:, 0], np.zeros(len(j))], -1)
    yaw = np.arctan2(fwd[:, 1], fwd[:, 0])
    sl = unit((g("l_shoulder") - g("r_shoulder")) * [1, 1, 0])
    twist = np.angle(np.exp(1j * (np.arctan2(-sl[:, 0], sl[:, 1]) - yaw)))
    tr = g("neck") - g("pelvis")
    lean = np.arctan2((tr * fwd).sum(-1), tr[:, 2])
    cy, sy = np.cos(-yaw), np.sin(-yaw)

    def bv(p):
        d = p - g("pelvis")
        return np.stack([cy * d[:, 0] - sy * d[:, 1], sy * d[:, 0] + cy * d[:, 1], d[:, 2]], -1) / H
    return dict(rw=bv(g("r_wrist")), lw=bv(g("l_wrist")), twist=twist, lean=lean)


def mirror_m(m):
    f = np.array([1.0, -1.0, 1.0])
    return dict(rw=m["lw"] * f, lw=m["rw"] * f, twist=-m["twist"], lean=m["lean"])


def landmark(j, kind):
    wl, wr = j[:, J["l_wrist"]], j[:, J["r_wrist"]]
    if kind == "high":                               # stance with one arm up (deny): that arm is the right one
        return None, "r" if wr[:, 2].mean() >= wl[:, 2].mean() else "l"
    if kind == "release":
        side = "r" if wr[:, 2].max() >= wl[:, 2].max() else "l"
        return int(np.argmax((wr if side == "r" else wl)[:, 2])), side
    sh = j[:, J["l_shoulder"]] - j[:, J["r_shoulder"]]
    X = unit(np.stack([sh[:, 1], -sh[:, 0], np.zeros(len(j))], -1))
    reach = [((w - j[:, J["neck"]]) * X).sum(-1) for w in (wl, wr)]
    side = "r" if reach[1].max() >= reach[0].max() else "l"
    if kind == "pass":
        return int(np.argmax(reach[0] + reach[1])), side
    return int(np.argmax(reach[1] if side == "r" else reach[0])), side


def sample(m, frames):
    i0 = np.clip(np.floor(frames).astype(int), 0, len(m["twist"]) - 1)
    i1 = np.minimum(i0 + 1, len(m["twist"]) - 1)
    f = np.clip(frames - i0, 0, 1)
    out = {}
    for k, v in m.items():
        ff = f[:, None] if v.ndim == 2 else f
        out[k] = v[i0] * (1 - ff) + v[i1] * ff
    return out


def clip_curves(name):
    pat, kind, filt = MAP[name]
    rx = re.compile(pat)
    a = A[name]
    res = []
    for fn in sorted(os.listdir(CONV)):
        if not rx.match(fn):
            continue
        z = np.load(os.path.join(CONV, fn))
        j, fps, H = z["joints"].astype(float), float(z["fps"]), float(z["height"])
        if kind in (None, "high"):
            fr = np.linspace(0, len(j) - 1, N)
            side = "r" if kind is None else landmark(j, kind)[1]
        else:
            lm, side = landmark(j, kind)
            if filt:
                dz = abs(j[lm, J["l_wrist"], 2] - j[lm, J["r_wrist"], 2]) / H
                if (filt == "two") != (dz < 0.08):
                    continue
            anchor = a.release if a.release is not None else (a.catch or 0.42)
            span = a.duration * fps / RETIME
            t0, t1 = lm - anchor * span, lm + (1 - anchor) * span
            if t0 < -0.25 * span or t1 > len(j) - 1 + 0.25 * span:
                continue
            fr = np.interp(np.linspace(0, 1, N), [0, anchor, 1], [t0, lm, t1])
        m = metrics(j, H)
        if side == "l":
            m = mirror_m(m)
        res.append((fn, sample(m, fr)))
    if not res:
        return None, []
    V = np.stack([np.concatenate([c["rw"], c["lw"]], 1) for _, c in res])
    d = np.array([np.linalg.norm(V - V[k], axis=-1).mean() for k in range(len(V))])
    k = int(np.argmin(d))
    return res[k][1], [fn for fn, _ in res]


def run_job(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from hoopsim.sim.runner import simulate
    start, seed, event, dur = job
    try:
        r = simulate(duration=dur, fps=30, seed=seed, start=start, required_event=event, max_event_attempts=1)
    except Exception:
        return []
    fr = r["frames"]
    jt = np.stack([f["joints"] for f in fr]).astype(float)
    acts = np.array([[str(x) for x in f["action"]] for f in fr])
    Hs = [p.body.height for p in r["game"].people]
    out = []
    for p in range(acts.shape[1]):
        col = acts[:, p]
        k = 0
        while k < len(col):
            e = k
            while e + 1 < len(col) and col[e + 1] == col[k]:
                e += 1
            name = col[k]
            if name in WANT:
                a = A[name]
                n_exp = a.duration * 30
                if a.loop or (e - k + 1) >= 0.7 * n_exp:
                    j = jt[k:e + 1, p]
                    m = metrics(j, Hs[p])
                    pat, kind, _ = MAP[name]
                    side = landmark(j, kind)[1] if kind else "r"
                    if side == "l":
                        m = mirror_m(m)
                    if a.loop:
                        fr_ = np.linspace(0, min(e - k, n_exp), N)
                    else:
                        fr_ = np.linspace(0, n_exp, N)
                        if fr_[-1] > e - k + 2:
                            fr_ = fr_ * (e - k) / fr_[-1]
                    out.append((name, sample(m, fr_)))
            k = e + 1
    return out


WANT = set(MAP)


def main():
    global WANT
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "out", "_dev", "adopt", "survey.npz"))
    a = ap.parse_args()
    if a.only:
        WANT = set(a.only.split(","))
    from scorecard import default_jobs
    jobs = default_jobs(a.seeds, 8.0)
    with get_context("fork").Pool(min(16, os.cpu_count()), maxtasksperchild=8) as pool:
        results = pool.map(run_job, jobs, chunksize=1)
    sims = {}
    for r in results:
        for name, c in r:
            sims.setdefault(name, []).append(c)
    rows, save = [], {}
    for name in sorted(WANT):
        clip, fns = clip_curves(name)
        inst = sims.get(name, [])
        if clip is None or not inst:
            rows.append((name, len(fns), len(inst), None))
            continue
        ours = {k: np.mean([c[k] for c in inst], 0) for k in inst[0]}
        er = np.linalg.norm(ours["rw"] - clip["rw"], axis=1)
        el = np.linalg.norm(ours["lw"] - clip["lw"], axis=1)
        dt = np.degrees(np.angle(np.exp(1j * (ours["twist"] - clip["twist"]))))
        dl = np.degrees(ours["lean"] - clip["lean"])
        rows.append((name, len(fns), len(inst), (er.mean(), el.mean(), np.abs(dt).mean(), np.abs(dl).mean(),
                                                 int(np.argmax(er + el)) / (N - 1))))
        for k in clip:
            save[f"{name}|clip|{k}"] = clip[k]
            save[f"{name}|ours|{k}"] = ours[k]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(a.out, **save)
    print(f"{'action':15s} clips  sims | wrist err (x H)  R     L  | twist  lean (deg) | worst tn")
    for name, nc, ns, v in sorted(rows, key=lambda r: -(r[3][0] + r[3][1]) if r[3] else 0):
        if v is None:
            print(f"{name:15s} {nc:5d} {ns:5d} | (no {'clip' if nc == 0 else 'sim instance'})")
        else:
            print(f"{name:15s} {nc:5d} {ns:5d} |      {v[0]:5.2f} {v[1]:5.2f} | {v[2]:5.0f} {v[3]:5.0f}      | {v[4]:.2f}")


if __name__ == "__main__":
    main()
