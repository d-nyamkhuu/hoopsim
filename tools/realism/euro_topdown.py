"""Top-down footwork comparison: current scripted euro vs Studio33 template euro (same seed), in the drive frame.

usage: python euro_topdown.py <repo> <off_clip> <on_clip> <template.json> <out.png>
"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

repo, off_dir, on_dir, tpl_path, out = sys.argv[1:6]
sys.path.insert(0, repo)
from sim2rim.core.skeleton import J  # noqa: E402

SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COL = {"l": "#2a78d6", "r": "#eb6834"}


def load(clip):
    g = np.load(f"{clip}/gt.npz"); s = json.load(open(f"{clip}/scene.json"))
    st = next(e for e in s["events"] if e["type"] == "shot_start"); h, f0 = st["player"], st["frame"]
    shot = next(e for e in s["events"] if e["type"] == "shot" and e["player"] == h)
    side = s["people_meta"][h]
    air = g["airborne"][:, h].astype(bool); toff = f0 + int(np.argmax(air[f0:])); land = toff + int(np.argmin(air[toff:]))
    jt = g["joints"][:, h].astype(float)
    team_side = 1 if np.linalg.norm(np.array([s["hoop"]["xy"][0] if "xy" in s["hoop"] else 0, 0])) else 1
    return dict(g=g, s=s, h=h, f0=f0, toff=toff, land=land, rel=shot["frame"], jt=jt, air=air)


def rim_xy(c):
    from sim2rim.core.court import get_court
    court = get_court(c["s"]["court"])
    rims = [court.rim_center(sd)[:2] for sd in (-1, 1)]
    return min(rims, key=lambda r: np.linalg.norm(r - c["jt"][c["toff"], J["pelvis"], :2]))


def plants(c, a, b):
    jt, out = c["jt"], []
    for sd in "lr":
        toe, heel = jt[:, J[sd + "_toe"]], jt[:, J[sd + "_heel"]]
        low = np.minimum(toe[:, 2], heel[:, 2]) < 0.035
        v = np.minimum(np.r_[9, np.linalg.norm(np.diff(toe[:, :2], axis=0), axis=1)], np.r_[9, np.linalg.norm(np.diff(heel[:, :2], axis=0), axis=1)]) * 30
        on = low & (v < 0.35) & ~c["air"]
        k = a
        while k <= b:
            if on[k]:
                j = k
                while j + 1 <= b and on[j + 1]:
                    j += 1
                if j - k >= 1:
                    m = (k + j) // 2
                    out.append(dict(foot=sd, f=k, toe=toe[m, :2], heel=heel[m, :2], ankle=jt[m, J[sd + "_ankle"], :2]))
                k = j + 1
            else:
                k += 1
    return sorted(out, key=lambda p: p["f"])


def drive_frame(c, rim):
    o = c["jt"][c["f0"], J["pelvis"], :2]
    y = (rim - o) / np.linalg.norm(rim - o); x = np.array([y[1], -y[0]])
    return lambda p: np.stack([(np.asarray(p) - o) @ x, (np.asarray(p) - o) @ y], -1)


def foot_poly(p, T):
    toe, heel = T(p["toe"]), T(p["heel"])
    d = toe - heel; n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-6)
    w = 0.055
    return np.array([heel + n * w * 0.8, toe + n * w, toe + d * 0.12 + n * w * 0.3, toe + d * 0.12 - n * w * 0.3, toe - n * w, heel - n * w * 0.8])


def panel(ax, c, title, rim, tpl_overlay=None, flip=False):
    T = drive_frame(c, rim)
    a, b = c["f0"] - 6, c["land"] + 6
    pel = T(c["jt"][a:b + 1, J["pelvis"], :2]); airm = c["air"][a:b + 1]
    ax.plot(*pel[~airm].T, color=INK2, lw=2, solid_capstyle="round", zorder=2)
    ax.plot(*pel[airm].T, color=INK2, lw=2, ls=(0, (2, 3)), zorder=2)
    ps = plants(c, c["f0"] - 2, c["toff"])
    for n, p in enumerate(ps):
        seg = np.stack([T(p["heel"]), T(p["toe"])])
        ax.plot(*seg.T, color=SURF, lw=11, solid_capstyle="round", zorder=4)
        ax.plot(*seg.T, color=COL[p["foot"]], lw=8, solid_capstyle="round", zorder=4)
        tip = T(p["toe"])
        left = flip or n == 0
        ax.annotate(f"{n + 1} {p['foot'].upper()}  {(p['f'] - c['f0']) / 30:.2f}s", tip, xytext=(-10 if left else 8, 2), textcoords="offset points",
                    ha="right" if left else "left", color=INK, fontsize=9, zorder=5)
    rp = T(rim)
    ax.add_patch(plt.Circle(rp, 0.2286, fill=False, ec=INK, lw=2, zorder=3))
    ax.annotate("rim", rp, xytext=(10, -14), textcoords="offset points", color=INK2, fontsize=9)
    for f, lab in ((c["toff"], "takeoff"), (c["rel"], "release")):
        q = T(c["jt"][f, J["pelvis"], :2]); ax.plot(*q, "o", ms=8, mfc=SURF, mec=INK, mew=2, zorder=5)
        ax.annotate(lab, q, xytext=(10, 4 if lab == "takeoff" else 8), textcoords="offset points", ha="left", color=INK2, fontsize=9) if flip else \
            ax.annotate(lab, q, xytext=(-10, 8), textcoords="offset points", ha="right", color=INK2, fontsize=9)
    q0 = T(c["jt"][c["f0"], J["pelvis"], :2]); ax.plot(*q0, "s", ms=8, mfc=INK, mec=SURF, mew=2, zorder=5)
    ax.annotate("gather", q0, xytext=(10, -14), textcoords="offset points", color=INK2, fontsize=9)
    if tpl_overlay is not None:
        ax.text(0.02, 0.40, tpl_overlay, transform=ax.transAxes, va="top", color=INK2, fontsize=9, linespacing=1.5,
                bbox=dict(fc=SURF, ec=GRID, boxstyle="round,pad=0.5"))
    ax.set_xlim(-2.9, 1.9)
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    ax.set_aspect("equal"); ax.grid(color=GRID, lw=0.6); ax.set_facecolor(SURF)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlabel("across the drive (m)", color=MUTED, fontsize=9)
    return ps


tpl = json.load(open(tpl_path))


def tpl_overlay(ps, T):
    """Best similarity fit of the template's plants (gather L, R, L) onto the simulated plants (drive frame)."""
    feet = tpl["feet"]; res = []
    for sd in "lr":
        c = np.array(feet[sd]["contact"], bool); pos = np.array(feet[sd]["pos"])[:, :2]; k = 0
        while k < len(c):
            if c[k]:
                j = k
                while j + 1 < len(c) and c[j + 1]:
                    j += 1
                res.append((k, sd, pos[k:j + 1].mean(0))); k = j + 1
            else:
                k += 1
    res.sort()
    if len(res) != len(ps) or [r[1] for r in res] != [p["foot"] for p in ps]:
        return None, None
    A = np.array([r[2] for r in res]); B = np.array([T(p["ankle"]) for p in ps])
    ma, mb = A.mean(0), B.mean(0); A0, B0 = A - ma, B - mb
    U, S, Vt = np.linalg.svd(A0.T @ B0); R = (U @ Vt).T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1; R = (U @ Vt).T
    s = S.sum() / (A0 ** 2).sum()
    return (s * (R @ A0.T)).T + mb, B


off, on = load(off_dir), load(on_dir)
fig, axes = plt.subplots(1, 2, figsize=(11, 8), facecolor=SURF, sharey=True)
panel(axes[0], off, "Current: scripted euro step", rim_xy(off), flip=True)
panel(axes[1], on, "Pilot: Studio33 euro step template", rim_xy(on),
      "sim  (raw Studio33 clip)\n"
      "R plant  0.33 s  (0.30)\n"
      "L plant  0.80 s  (0.63)\n"
      "takeoff  0.90 s  (0.78)\n"
      "R-to-L step  0.95 x ht  (1.18)\n"
      "peak speed  4.0 m/s  (5.8)\n"
      "flight speed  3.0 m/s\n"
      "clip slowed x1.12 in time and\n"
      "x0.81 in distance on purpose")
axes[0].set_ylabel("toward the rim (m)", color=MUTED, fontsize=9)
from matplotlib.lines import Line2D
handles = [Line2D([], [], color=COL["l"], lw=8, solid_capstyle="round", label="left foot plant (heel to toe)"),
           Line2D([], [], color=COL["r"], lw=8, solid_capstyle="round", label="right foot plant"),
           Line2D([], [], color=INK2, lw=2, label="pelvis path (ground)"), Line2D([], [], color=INK2, lw=2, ls=(0, (2, 3)), label="pelvis path (airborne)")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
fig.suptitle("Euro step footwork, top-down (same seed; gather at origin, rim straight ahead)", color=INK, fontsize=13, x=0.02, ha="left")
fig.tight_layout(rect=(0, 0.06, 1, 0.95))
fig.savefig(out, dpi=150, facecolor=SURF)
print("saved", out)
