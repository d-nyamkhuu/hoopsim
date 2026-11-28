import json, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
v = json.load(open(sys.argv[1])); out = sys.argv[2]; t = float(sys.argv[3])
times = np.array(v["times"]); i = int(np.argmin(np.abs(times - t)))
views = [("from the side (drive left->right)", 0, 0), ("from the rim (front)", 0, 180 - 90 - 90), ("from above", 89, -90)]
views = [("side: drive goes left->right", 0, -90), ("front: seen from the rim", 0, 0), ("top-down", 89, -90)]
fig = plt.figure(figsize=(18, 12), dpi=80)
for r, a in enumerate(v["actors"][:2]):
    P = np.array(a["pts"][i]); hand = a["hand"]; b = np.array(a["ball"][i])
    hp = np.array([P[s1] for s0, s1 in a["segs"] if hand[s1]]); ctr = hp.mean(0)
    for c, (nm, el, az) in enumerate(views):
        ax = fig.add_subplot(2, 3, r * 3 + c + 1, projection="3d")
        for s0, s1 in a["segs"]:
            ax.plot(*P[[s0, s1]].T, color="#eb6834" if hand[s1] else "#333", lw=1.4 if hand[s1] else 2.5)
        u, w = np.mgrid[0:2 * np.pi:24j, 0:np.pi:12j]
        ax.plot_wireframe(b[0] + 0.1194 * np.cos(u) * np.sin(w), b[1] + 0.1194 * np.sin(u) * np.sin(w), b[2] + 0.1194 * np.cos(w), color="#2a78d6", lw=0.3)
        R = 0.45
        ax.set_xlim(ctr[0] - R, ctr[0] + R); ax.set_ylim(ctr[1] - R, ctr[1] + R); ax.set_zlim(ctr[2] - R, ctr[2] + R)
        ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=el, azim=az); ax.set_title(f"{a['name'][:26]} t={times[i]:+.2f}\n{nm}", fontsize=11)
plt.tight_layout(); plt.savefig(out)
