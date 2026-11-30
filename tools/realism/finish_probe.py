"""Probe finishing moves (layup family, dunks, floater, euro step) with footwork templates on or off.

    python tools/realism/finish_probe.py [--kinds layup,dunk] [--seeds 10] [--templates 0|1] [--json out.json]

Per execution: distances to the rim at gather / takeoff / release, made, travel calls, fit error, planted-foot
skate (p90), both-feet-high frames, flight tilt max, gather->takeoff time and plants. Runs all cores.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
KINDS = ["layup", "finger_roll", "floater", "dunk", "dunk_onehand", "euro_step", "reverse_layup"]


def one(job):
    kind, seed = job
    from sim2rim.sim.runner import simulate
    from sim2rim.core.skeleton import J
    from metrics import contact_skate
    try:
        oc = {"layup": ["make_layup"], "floater": ["make_floater"], "dunk": ["dunk"]}.get(kind)
        r = simulate(required_event=f"shot_start:{kind}", duration=8 if oc else 7, seed=seed, fps=30,
                     max_event_attempts=10 if oc else 3, outcomes=oc)
    except Exception as e:
        return dict(kind=kind, seed=seed, ok=False, err=str(e)[:80])
    fs, ev, g = r["frames"], r["events"], r["game"]
    st = next(e for e in ev if e["type"] == "shot_start" and e["attrs"].get("kind") == kind)
    h, f0 = st["player"], st["frame"]
    shot = next((e for e in ev if e["type"] == "shot" and e["player"] == h and e["frame"] >= f0), None)
    made = any(e["type"] == "made" for e in ev if e["frame"] >= f0)
    travel = sum("travel" in str(e.get("attrs", {}).get("kind", "")) or e["type"] == "travel" for e in ev)
    rim = g.c.rim_center(g.side(g.people[h].team))[:2]
    air = np.array([f["airborne"][h] for f in fs])
    pos = np.array([f["pos"][h] for f in fs])
    if not air[f0:].any():
        return dict(kind=kind, seed=seed, ok=False, err="no takeoff")
    toff = f0 + int(np.argmax(air[f0:]))
    land = toff + (int(np.argmin(air[toff:])) if (~air[toff:]).any() else len(air) - toff - 1)
    jt = np.stack([f["joints"] for f in fs]).astype(float)
    cut = np.array([f["cut"] for f in fs])
    fc = np.array([f["foot_contact"][h] for f in fs])
    sk = contact_skate(jt[f0:toff + 1, [h]], air[f0:toff + 1, None], cut[f0:toff + 1], fps=30)
    plants = int(sum(((~fc[k - 1, i]) & fc[k, i]) for k in range(f0 + 1, toff + 1) for i in range(2)))
    seg = slice(f0, land + 1)
    ank = (jt[seg, h, J["l_ankle"]] + jt[seg, h, J["r_ankle"]]) / 2
    ax = jt[seg, h, J["head_top"]] - ank
    tilt = np.degrees(np.arctan2(np.linalg.norm(ax[:, :2], axis=1), ax[:, 2]))
    am = air[seg].astype(bool)
    hi = jt[f0:toff, h][:, [J["l_ankle"], J["r_ankle"]], 2].min(-1) > 0.16
    d = lambda k: float(np.linalg.norm(pos[k] - rim))
    return dict(kind=kind, seed=seed, ok=True, made=bool(made), travel=int(travel), gather=d(f0), takeoff=d(toff),
                release=d(shot["frame"]) if shot else None, pre=(toff - f0) / 30, plants=plants,
                skate=float(np.percentile(sk, 90)) if len(sk) else 0.0, both_high=int(hi.sum()),
                tilt_air=float(tilt[am].max()) if am.any() else 0.0)


def summary(rows):
    out = {}
    for kind in sorted({r["kind"] for r in rows}):
        R = [r for r in rows if r["kind"] == kind and r["ok"]]
        if not R:
            out[kind] = dict(n=0)
            continue
        m = lambda k: float(np.median([r[k] for r in R if r[k] is not None])) if any(r[k] is not None for r in R) else None
        out[kind] = dict(n=len(R), made=sum(r["made"] for r in R),
                         travel=sum(r["travel"] for r in R), gather=m("gather"), takeoff=m("takeoff"), release=m("release"),
                         pre=m("pre"), plants=m("plants"), skate=m("skate"), both_high=sum(r["both_high"] for r in R),
                         tilt_air=max(r["tilt_air"] for r in R))
    return out


GATES = dict(made_drop=1, release_shift=0.30, skate=1.0, both_high=2, tilt_extra=3.0, tilt_min=18.0)


def gate(cur, ref, kind=None):
    """Current scripted run vs reference run of the same move."""
    fails = []
    if cur["made"] < ref["made"] - GATES["made_drop"]:
        fails.append(f"made {cur['made']} vs {ref['made']}")
    if cur["release"] is not None and ref.get("release") is not None and abs(cur["release"] - ref["release"]) > GATES["release_shift"]:
        fails.append(f"release {cur['release']:.2f} vs {ref['release']:.2f}")
    if cur["skate"] > GATES["skate"]:
        fails.append(f"skate {cur['skate']:.2f}")
    if cur["both_high"] > GATES["both_high"]:
        fails.append(f"both_high {cur['both_high']}")
    if cur["tilt_air"] > max(GATES["tilt_min"], ref["tilt_air"] + GATES["tilt_extra"]):
        fails.append(f"tilt {cur['tilt_air']:.0f} vs {ref['tilt_air']:.0f}")
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--json")
    ap.add_argument("--gate", help="baseline probe json to gate this run against")
    a = ap.parse_args()
    jobs = [(k, s) for k in a.kinds.split(",") for s in range(a.seeds)]
    with get_context("fork").Pool(max(1, (os.cpu_count() or 2) - 2), maxtasksperchild=6) as pool:
        rows = pool.map(one, jobs, chunksize=1)
    S = summary(rows)
    print(f"{'kind':14s} {'n':>3} {'made':>4} {'trav':>4} {'gather':>6} {'takeoff':>7} {'release':>7} {'pre s':>5} {'plants':>6} {'skate':>5} {'hi':>3} {'tilt':>4}")
    f = lambda x, p=2: "-" if x is None else f"{x:.{p}f}"
    for k, v in S.items():
        if not v["n"]:
            print(f"{k:14s}   0"); continue
        print(f"{k:14s} {v['n']:3d} {v['made']:4d} {v['travel']:4d} {f(v['gather']):>6} {f(v['takeoff']):>7} {f(v['release']):>7} "
              f"{f(v['pre']):>5} {f(v['plants'],0):>6} {f(v['skate']):>5} {v['both_high']:3d} {f(v['tilt_air'],0):>4}")
    errs = [r for r in rows if not r["ok"]]
    if errs:
        print("not ok:", [(r["kind"], r["seed"], r["err"]) for r in errs][:8])
    if a.json:
        json.dump(dict(rows=rows, summary=S), open(a.json, "w"), indent=1, default=float)
    if a.gate:
        off = {}
        for path in a.gate.split(","):
            off.update(json.load(open(path))["summary"])
        print("\ngates (template vs scripted):")
        for k, v in S.items():
            if v.get("n") and off.get(k, {}).get("n"):
                fl = gate(v, off[k], k)
                print(f"  {k:14s} {'PASS' if not fl else 'FAIL: ' + ', '.join(fl)}")


if __name__ == "__main__":
    main()
