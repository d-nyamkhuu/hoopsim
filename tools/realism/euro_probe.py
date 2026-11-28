"""Simulate euro_step showcases and report geometry/timing/footwork metrics.

usage: python -I euro_probe.py <repo> <out_prefix> <seed> [<seed> ...]
Writes <out_prefix>_<seed>.npz (joints/pos/vel/yaw/airborne/foot_contact for the shooter) and prints a table.
"""
import sys
import numpy as np

repo, prefix, seeds = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]]
sys.path.insert(0, repo)
sys.path.insert(0, repo + "/tests")
from hoopsim.sim.runner import simulate  # noqa: E402
from hoopsim.core.skeleton import J  # noqa: E402
from metrics import contact_skate, showcase_metrics  # noqa: E402

for seed in seeds:
    r = simulate(required_event="euro_step", duration=7, seed=seed, fps=30, max_event_attempts=1)
    fs, ev, g = r["frames"], r["events"], r["game"]
    try:
        gather = next(e for e in ev if e["type"] == "shot_start" and e["attrs"].get("kind") == "euro_step")
    except StopIteration:
        print(f"seed {seed}: no euro_step"); continue
    h = gather["player"]; f0 = gather["frame"]
    shot = next((e for e in ev if e["type"] == "shot" and e["player"] == h and e["frame"] >= f0), None)
    made = any(e["type"] == "made" for e in ev)
    travel = [e for e in ev if "travel" in e["type"]]
    side = g.side(g.people[h].team); rim = g.c.rim_center(side)[:2]
    air = np.array([f["airborne"][h] for f in fs]); pos = np.array([f["pos"][h] for f in fs]); vel = np.array([f["vel"][h] for f in fs])
    toff = f0 + int(np.argmax(air[f0:])); land = toff + int(np.argmin(air[toff:])) if air[toff:].any() else toff
    fc = np.array([f["foot_contact"][h] if "foot_contact" in f else (False, False) for f in fs])
    # count plants (contact rising edges) between gather and takeoff
    plants = sum(int((~fc[k - 1, i]) & fc[k, i]) for k in range(f0 + 1, toff + 1) for i in range(2))
    jt = np.stack([f["joints"] for f in fs]).astype(float)
    cut = np.array([f["cut"] for f in fs])
    sk = contact_skate(jt[f0:toff + 1, [h]], air[f0:toff + 1, None], cut[f0:toff + 1], fps=30)
    m = showcase_metrics(r)
    # body-axis tilt (ankle midpoint -> head top) and trunk tilt (pelvis -> neck) from vertical, gather..landing
    def tilt(a, b):
        v = jt[a:b, h, J[b_]] if False else None
    seg = slice(f0, land + 1)
    ank = (jt[seg, h, J["l_ankle"]] + jt[seg, h, J["r_ankle"]]) / 2
    ax = jt[seg, h, J["head_top"]] - ank; tr = jt[seg, h, J["neck"]] - jt[seg, h, J["pelvis"]]
    body = np.degrees(np.arctan2(np.linalg.norm(ax[:, :2], axis=1), ax[:, 2])); trunk = np.degrees(np.arctan2(np.linalg.norm(tr[:, :2], axis=1), tr[:, 2]))
    am = air[seg].astype(bool); spd = np.linalg.norm(vel[seg], axis=1)
    m["body_air"], m["body_gnd"], m["trunk_max"] = body[am].max() if am.any() else 0, body[~am].max(), trunk.max()
    m["v_gnd"], m["v_air"] = spd[~am].max(), spd[am].mean() if am.any() else 0
    d = lambda k: float(np.linalg.norm(pos[k] - rim))
    print(f"seed {seed}: gather f{f0} {d(f0):.2f} m from rim @ {np.linalg.norm(vel[f0]):.1f} m/s | takeoff f{toff} (+{(toff - f0) / 30:.2f}s) "
          f"{d(toff):.2f} m @ {np.linalg.norm(vel[toff]):.1f} m/s | release f{shot['frame'] if shot else None} {d(shot['frame']) if shot else float('nan'):.2f} m | "
          f"land {d(land):.2f} m | plants pre-takeoff {plants} | travel {len(travel)} | made {made} | skate mean {sk.mean() if len(sk) else 0:.2f} m/s "
          f"| both_high {m['both_high']} twist {m['max_foot_twist_deg']:.0f} | tilt body air {m['body_air']:.0f} gnd {m['body_gnd']:.0f} trunk {m['trunk_max']:.0f} deg | v gnd max {m['v_gnd']:.1f} air {m['v_air']:.1f}")
    np.savez_compressed(f"{prefix}_{seed}.npz", joints=jt, pos=pos, vel=vel, f0=f0, toff=toff, h=h, rim=rim,
                        yaw=np.array([f["yaw"][h] for f in fs]), air=air, fc=fc)
