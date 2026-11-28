import sys; sys.path.insert(0, sys.argv[1])
import numpy as np
from hoopsim.sim.runner import simulate
made_n = 0; seeds = [int(s) for s in sys.argv[2:]]
for seed in seeds:
    r = simulate(duration=7, seed=seed, fps=30, start="euro_step")
    fs, ev, g = r["frames"], r["events"], r["game"]
    st = next(e for e in ev if e["type"] == "shot_start"); h = st["player"]; f0 = st["frame"]
    shot = next((e for e in ev if e["type"] == "shot" and e["player"] == h), None)
    made = any(e["type"] == "made" for e in ev); made_n += made
    side = g.side(g.people[h].team); rim = g.c.rim_center(side)[:2]
    air = np.array([f["airborne"][h] for f in fs]); toff = f0 + int(np.argmax(air[f0:]))
    pos = np.array([f["pos"][h] for f in fs]); vel = np.array([f["vel"][h] for f in fs])
    rel = pos[shot["frame"]] - rim if shot else np.array([np.nan, np.nan])
    tpl = g.people[h].act.template
    print(f"seed {seed}: gather {np.linalg.norm(rim-pos[f0]):.2f} m | takeoff {np.linalg.norm(rim-pos[toff]):.2f} m @ {np.linalg.norm(vel[toff]):.1f} m/s | release toward-court {-side*rel[0]:+.2f} m, |{np.linalg.norm(rel):.2f}| m | made {made} | fit err {getattr(tpl, 'fit_err', float('nan')):.2f}")
print(f"made {made_n}/{len(seeds)}")
