import json, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
res = np.load(sys.argv[1], allow_pickle=True).item(); view = json.load(open(sys.argv[2])); out = sys.argv[3]
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SER = [("mocap", "Studio33", "#2a78d6"), ("pilot", "Pilot", "#eb6834"), ("scripted", "Scripted", "#1baf7a")]
ev = {k: a["events"] for k, a in zip(("mocap", "pilot", "scripted"), view["actors"])}
rel = {"mocap": ev["mocap"]["clip ends (takeoff)"], "pilot": ev["pilot"]["release"], "scripted": ev["scripted"]["release"]}
toff = {"mocap": ev["mocap"]["clip ends (takeoff)"], "pilot": ev["pilot"]["takeoff"], "scripted": ev["scripted"]["takeoff"]}
gap = lambda r: np.linalg.norm(r["l"]["rel"] - r["r"]["rel"], axis=-1) * 100
PANELS = [
    ("Hands height above the chest bone (cm, wrist midpoint)", lambda r: 50 * (r["l"]["rel"][:, 2] + r["r"]["rel"][:, 2])),
    ("Hands distance in front of the chest (cm, wrist midpoint)", lambda r: 50 * (r["l"]["rel"][:, 0] + r["r"]["rel"][:, 0])),
    ("Wrist-to-wrist distance (cm)", gap),
    ("Finger curl, index to pinky (deg, both hands)", lambda r: 0.5 * (r["l"]["curl"][:, 1:].mean(1) + r["r"]["curl"][:, 1:].mean(1))),
    ("Thumb curl (deg, both hands)", lambda r: 0.5 * (r["l"]["curl"][:, 0] + r["r"]["curl"][:, 0])),
    ("Finger spread, index to pinky (deg, both hands)", lambda r: 0.5 * (r["l"]["spread"] + r["r"]["spread"])),
]
fig, axes = plt.subplots(2, 3, figsize=(16, 8.6), dpi=110, facecolor=SURF)
fig.subplots_adjust(left=0.05, right=0.95, top=0.86, bottom=0.08, hspace=0.42, wspace=0.28)
for ax, (title, fn) in zip(axes.ravel(), PANELS):
    ax.set_facecolor(SURF); ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9); ax.set_title(title, loc="left", color=INK, fontsize=11.5, pad=8)
    ax.axvline(0, color=MUTED, lw=0.8, ls=":")
    if "Wrist" in title:
        ax.axhspan(24, 32, color="#efeee9", zorder=0); ax.text(-0.22, 28, "palms on a 24 cm ball", color=INK2, fontsize=8.5, ha="left", va="center")
    ends = []
    for key, name, col in SER:
        r = res[key]; t = r["t"]; y = fn(r)
        m = (t >= -0.25) & (t <= rel[key] + 2e-3)
        ax.plot(t[m], y[m], color=col, lw=2, solid_capstyle="round")
        ti = np.argmin(np.abs(t - toff[key])); ax.plot([t[ti]], [y[ti]], "o", ms=6, color=col, mec=SURF, mew=1.5, zorder=4)
        ends.append((t[m][-1], y[m][-1], name, col))
    lo, hi = ax.get_ylim(); sep = (hi - lo) * 0.075
    ends.sort(key=lambda e: e[1]); placed = []
    for x, y, name, col in ends:
        yy = max([y] + [p + sep for p in placed if abs(x - 1.45) < 0.4]) if placed else y
        placed.append(yy); ax.text(x + 0.06, yy, name, color=INK2, fontsize=8.5, va="center")
    ax.set_xlim(-0.25, 1.5); ax.set_xlabel("seconds from the gather", color=MUTED, fontsize=9)
fig.suptitle("Euro step hands: Studio33 mocap vs sim (pilot template and scripted)", x=0.05, ha="left", color=INK, fontsize=15, y=0.975)
fig.text(0.05, 0.915, "Dot = takeoff (Studio33: end of clip); sim lines stop at release. Trunk-relative: 'chest' = top spine bone, 'in front' = along the chest's facing. "
         "Studio33 played 1.12x slower (pilot timing).", color=INK2, fontsize=10)
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=c, lw=2) for _, _, c in SER], [n for _, n, _ in SER], loc="upper right", bbox_to_anchor=(0.95, 0.985), ncol=3, frameon=False, fontsize=10, labelcolor=INK2)
fig.savefig(out, facecolor=SURF); print("saved", out)
