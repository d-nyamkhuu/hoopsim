"""Measure sim2rim ActionDef key parameters (crouch, lean, twist, rw, lw, jump, release) from a converted clip.

usage: python -I fit_action_keys.py <repo> <clip.npz> <action_name>
"""
import sys
import numpy as np

repo, clip, action = sys.argv[1:4]
sys.path.insert(0, repo)
from sim2rim.core.skeleton import J, Body  # noqa: E402
from sim2rim.sim.motion import A, _keys_at, _key_value  # noqa: E402

c = np.load(clip)
jt, fps = c["joints"].astype(float), float(c["fps"])
H = float(c["height"])
b = Body(height=H)
T = len(jt)
g = lambda n: jt[:, J[n]]


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# body frame from the hips (yaw only), chest frame from shoulders
hip_l = unit((g("l_hip") - g("r_hip")) * [1, 1, 0])
fwd = np.stack([hip_l[:, 1], -hip_l[:, 0], np.zeros(T)], -1)
yaw_body = np.arctan2(fwd[:, 1], fwd[:, 0])
sh_l = unit((g("l_shoulder") - g("r_shoulder")) * [1, 1, 0])
yaw_chest = np.arctan2(-sh_l[:, 0], sh_l[:, 1])
twist = np.angle(np.exp(1j * (yaw_chest - yaw_body)))
trunk = g("neck") - g("pelvis")
lean = np.arctan2((trunk * fwd).sum(-1), trunk[:, 2])
floor = min(g("l_toe")[:, 2].min(), g("r_toe")[:, 2].min(), g("l_heel")[:, 2].min(), g("r_heel")[:, 2].min())
pel_z = g("pelvis")[:, 2] - floor
feet_z = np.minimum.reduce([g(n)[:, 2] - floor for n in ("l_toe", "r_toe", "l_heel", "r_heel")])
airborne = feet_z > 0.04 * H / 2.0
crouch = (0.985 * b.hip_h - pel_z) / H


def body_vec(p):
    d = p - np.stack([g("pelvis")[:, 0], g("pelvis")[:, 1], np.full(T, floor) + pel_z], -1)
    cy, sy = np.cos(-yaw_body), np.sin(-yaw_body)
    return np.stack([cy * d[:, 0] - sy * d[:, 1], sy * d[:, 0] + cy * d[:, 1], d[:, 2]], -1) / H


rw, lw = body_vec(g("r_wrist")), body_vec(g("l_wrist"))
hand = "r" if g("r_wrist")[:, 2].max() >= g("l_wrist")[:, 2].max() else "l"
air = np.flatnonzero(airborne)
take, land = (int(air[0]), int(air[-1])) if len(air) else (None, None)
wz = g(hand + "_wrist")[:, 2]
rel = int(np.argmax(wz)) if take is None else int(take + np.argmax(wz[take:land + 1]))

adef = A[action]
print(f"clip {clip.split('/')[-1]}: {T} frames = {T / fps:.2f}s (ours {adef.duration:.2f}s); shooting hand {hand}")
print(f"  airborne frames {take}-{land} -> tn {take / (T - 1):.2f}-{land / (T - 1):.2f} (ours jump={adef.jump}); "
      f"release~wrist peak tn {rel / (T - 1):.2f} (ours {adef.release}); jump height {feet_z.max():.2f} m")
# align clip time to ours through the release landmark
ours_rel = adef.release if adef.release is not None else 0.5
def clip_frame(tn):
    return float(np.interp(tn, [0, ours_rel, 1], [0, rel, T - 1]))
print(f"  {'tn':>5s} | {'crouch':>13s} | {'lean':>13s} | {'twist':>13s} | {'rw (fwd,left,up)':>36s}")
print(f"  {'':>5s} | {'ours  clip':>13s} | {'ours  clip':>13s} | {'ours  clip':>13s} | {'ours':>17s}  {'clip':>17s}")
for tn, key in adef.keys:
    f = int(round(clip_frame(tn)))
    i, u = _keys_at(adef, tn)
    ours = {k: _key_value(adef, i, u, k, 0.0) for k in ("crouch", "lean", "twist")}
    orw = _key_value(adef, i, u, "rw", None)
    orw_s = "(%5.2f,%5.2f,%5.2f)" % tuple(orw) if isinstance(orw, (tuple, list, np.ndarray)) and len(orw) == 3 else f"{str(orw):>17s}"
    print(f"  {tn:5.2f} | {ours['crouch']:5.2f} {crouch[f]:6.2f} | {ours['lean']:5.2f} {lean[f]:6.2f} | {ours['twist']:5.2f} {twist[f]:6.2f} | "
          f"{orw_s}  ({rw[f, 0]:5.2f},{rw[f, 1]:5.2f},{rw[f, 2]:5.2f})  lw ({lw[f, 0]:5.2f},{lw[f, 1]:5.2f},{lw[f, 2]:5.2f})")
