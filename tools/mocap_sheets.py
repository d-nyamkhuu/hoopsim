"""Stick-figure sheets of the animator alone (no game): side and front views of consecutive frames for
walk, jog, sprint, shuffle, backpedal and stop-and-go, with the mocap layer off (top) and on (bottom).
    python tools/mocap_sheets.py [out_dir]
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hoopsim.sim.motion as MO  # noqa: E402
from hoopsim.core.skeleton import Body, BONES, J  # noqa: E402

DT = 1 / 30


def run(case, mocap, seed=1, n=150, height=2.0):
    MO.USE_MOCAP = mocap
    rng = np.random.default_rng(seed)
    b = Body(height)
    an = MO.Animator(b, rng)
    pos, vel = np.zeros(2), np.zeros(2)
    out = []
    for k in range(n):
        t = k * DT
        yaw = 0.0
        if case == "walk":
            tv = np.array([1.3, 0.0])
        elif case == "jog":
            tv = np.array([3.0, 0.0])
        elif case == "run":
            tv = np.array([4.5, 0.0])
        elif case == "sprint":
            tv = np.array([7.0, 0.0])
        elif case == "shuffle":
            tv = np.array([0.0, 2.5])
        elif case == "backpedal":
            tv = np.array([-2.5, 0.0])
        elif case == "stopgo":
            tv = np.array([5.0 if (t < 1.5 or t > 3.0) else 0.0, 0.0])
        dv = tv - vel
        dn = np.linalg.norm(dv)
        amax = (7.0 if np.linalg.norm(tv) < np.linalg.norm(vel) else 5.0) * DT
        vel = vel + (dv if dn <= amax else dv * amax / dn)
        pos = pos + vel * DT
        act = MO.ActionState("defense" if case == "shuffle" and seed % 2 == 0 else "idle")
        jt, ball, info = an.update(t, DT, pos, vel, yaw, act)
        out.append(jt.copy())
    return np.array(out)


def draw(ax, jt, k, off, view, col):
    pel = jt[J["pelvis"]]
    for a, c in BONES:
        p, q = jt[J[a]] - pel * np.array([1, 1, 0]), jt[J[c]] - pel * np.array([1, 1, 0])
        cc = "tab:red" if (a[:2] == "l_" or c[:2] == "l_") else ("tab:blue" if (a[:2] == "r_" or c[:2] == "r_") else "k")
        h = 0 if view == "side" else 1
        sg = 1 if view == "side" else -1
        ax.plot([sg * p[h] + off, sg * q[h] + off], [p[2], q[2]], "-", color=cc, lw=1.1)


def sheet(case, out_dir, frames):
    fig, axs = plt.subplots(4, 1, figsize=(16, 13.5))
    for row, (mocap, view) in enumerate(((False, "side"), (True, "side"), (False, "front"), (True, "front"))):
        jt = run(case, mocap)
        ax = axs[row]
        ax.axhline(0, color="0.7", lw=0.6)
        for i, k in enumerate(frames):
            draw(ax, jt[k], k, i * 1.05, view, None)
            ax.text(i * 1.05 - 0.2, -0.22, f"f{k}", fontsize=7)
        ax.set_aspect("equal")
        ax.set_ylim(-0.3, 2.25)
        ax.set_title(f"{case}: {'MOCAP' if mocap else 'procedural (before)'} — {view} view, red = left, blue = right")
    plt.tight_layout()
    p = os.path.join(out_dir, f"sheet_{case}.png")
    plt.savefig(p, dpi=80)
    plt.close(fig)
    return p


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "plots"
    os.makedirs(out, exist_ok=True)
    cases = sys.argv[2].split(",") if len(sys.argv) > 2 else ["walk", "jog", "run", "sprint", "shuffle", "backpedal", "stopgo"]
    for case in cases:
        fr = list(range(60, 88, 2)) if case != "stopgo" else list(range(36, 120, 6))
        if case == "walk":
            fr = list(range(60, 102, 3))
        print(sheet(case, out, fr))
