"""Contact-constrained arm retargeting for basketball shots, passes, catches and dribbles."""
from functools import lru_cache
import math
import os
from pathlib import Path

import numpy as np

from .mocap import LIB_DIRS, chest_frame
from .motion import A, DRIBBLES, smooth
from ..core.skeleton import J, arm_ik, unit

ALIASES = {
    **dict.fromkeys(("finger_roll", "reverse_layup", "euro_step", "dunk_onehand", "floater"), "layup"),
    **dict.fromkeys(("pass_handoff", "pass_skip", "pass_bounce", "pass_overhead", "inbound_pass"), "pass_chest"),
    **dict.fromkeys(("behind_back", "hesitation", "spin_move", "dribble_protect"), "dribble"),
    "pump_fake": "jump_shot", "running_catch": "catch",
}
_RELEASE_ALIGN = {"dunk_onehand", "euro_step", "finger_roll", "reverse_layup", "pass_skip", "pass_handoff"}
_POCKET_ACTIONS = {"catch", "running_catch", "rebound", "jump_shot", "set_shot", "free_throw"}
# Actions whose elbows follow the keyed pole (elbow under the held ball), not the recording, before release:
# pulling the elbow toward a recording whose wrist path differs from the held ball twists shoulders 90-125 deg
# outside normal ROM on finishes.
_KEYED_ELBOW = {"layup", "finger_roll", "reverse_layup", "euro_step", "dunk_onehand", "floater", "dunk"}


@lru_cache(maxsize=1)
def library():
    if os.getenv("HOOPSIM_MOCAP", "1") == "0" or os.getenv("HOOPSIM_MOCAP_ACTIONS", "1") == "0":
        return {}
    for folder in LIB_DIRS:
        if (path := Path(folder) / "actions.npz").is_file():
            with np.load(path) as data:
                return dict(data)
    return {}


def retarget(joints, body, name, phase, mirrored, hand, weight):
    """Pose the recorded skeleton while preserving original hand and release targets."""
    lib = library()
    source = name if name in lib else ALIASES.get(name, name)
    curves = lib.get(source)
    if curves is None or weight <= 0:
        return joints
    capture_phase = phase
    if name == "running_catch" and source != name:
        capture_phase = np.interp(phase, [0, A[name].catch, 1], [0, A[source].catch, 1])
    elif name == "pump_fake" and source != name:
        capture_phase = np.interp(phase, [0, 0.45, 0.55, 1], [0, 0.42, 0.42, 0])
    elif name in _RELEASE_ALIGN and source != name:
        capture_phase = np.interp(phase, [0, A[name].release, 1], [0, A[source].release, 1])
    index = np.clip(capture_phase, 0, 1) * (len(curves) - 1)
    i = min(int(index), len(curves) - 2)
    pose = curves[i] + (index - i) * (curves[i + 1] - curves[i])
    if mirrored:
        pose = pose[::-1] * [1, -1, 1]
    joints = joints.copy()
    axes = np.stack(chest_frame(joints[J["l_shoulder"]], joints[J["r_shoulder"]]), axis=1)
    release = A[name].release
    scale = (0.40 if name.startswith("pass") or name == "inbound_pass" else 0.65) * (
        0.22 if name in _RELEASE_ALIGN else 1.0)
    load = 0.18 if name in _POCKET_ACTIONS else 0.8   # elbow pull toward the recorded upper arm
    for n, side in enumerate(("l", "r")):
        sh, el, wr, palm = (J[f"{side}_{k}"] for k in ("shoulder", "elbow", "wrist", "hand"))
        upper, lower = pose[n] @ axes.T
        shoulder, old_wrist = joints[sh], joints[wr].copy()
        free = float(side != hand) if source == "dribble" else (
            smooth((phase - release) / 0.15) if release is not None else 0.0)
        if name in _KEYED_ELBOW:
            # the recorded layup's elbows flare out on the rise (pinned at the 60 deg cap by steady_elbows): keep the
            # keyed pole (elbow under the ball, ~25 deg out like Studio33 layups) until the release, then hand the
            # follow-through back to the recording (the keyed pole alone left the off elbow out at shoulder height)
            load = 0.8 * free
        blend = weight * free * scale
        target = old_wrist + blend * (shoulder + body.upper_arm * upper + body.forearm * lower - old_wrist)
        el_dir = unit(joints[el] - shoulder)
        elbow, wrist = arm_ik(shoulder, target, body.upper_arm, body.forearm, el_dir + weight * load * (upper - el_dir))
        joints[el] = elbow
        if blend > 0:
            joints[wr] = wrist
            fingers = unit(wrist - elbow)
            if source in ("jump_shot", "free_throw", "layup"):
                keyed = unit(joints[palm] - old_wrist)
                fingers = unit(keyed + blend * (fingers - keyed))
            joints[palm] = wrist + np.linalg.norm(joints[palm] - old_wrist) * fingers
    return joints


def apply_capture(frames, people, fps):
    """Blend out before an interrupted action or crossover, including unscheduled turnovers."""
    poses = [frame.pop("_capture") for frame in frames]
    lib = library()
    if not lib:
        return
    for person in people:
        pid = person.pid
        boundaries, prev = [], None
        for i, (frame, pose) in enumerate(zip(frames, poses)):
            key = (frame["action"][pid], pose[pid][1], pose[pid][2])
            if prev != key or frame["cut"]:
                boundaries.append(i)
            prev = key
        for first, end in zip(boundaries, boundaries[1:] + [len(frames)]):
            name = frames[first]["action"][pid]
            if name not in lib and ALIASES.get(name, name) not in lib:
                continue
            start = poses[first][pid][1] if (first == 0 and not frames[first]["cut"]) else frames[first]["t"]
            stop = frames[end]["t"] if end < len(frames) else float("inf")
            fade = 0.30 if name in DRIBBLES else 0.14
            recovery = 0.32 if name in ("jump_shot", "free_throw") else 0.12
            for i in range(first, end):
                frame = frames[i]
                phase, _, mirror, hand = poses[i][pid]
                weight = smooth(min(frame["t"] - start, stop - frame["t"]) / fade)
                if not A[name].loop:
                    weight *= smooth((1 - phase) * A[name].duration / recovery)
                frame["joints"][pid] = retarget(frame["joints"][pid], person.body, name, phase, mirror, hand, weight)


ELBOW_TURN_RATE = np.radians(420.0)   # max elbow swivel about the shoulder->wrist line, rad/s
_RAISED_MAX_OUT = np.radians(60.0)    # elbow flare limit once the hand is well above the shoulder
_MID_MAX_OUT = np.radians(80.0)       # ... with the hand around chest / shoulder height


_SH_ROT_LO, _SH_ROT_HI = -95.0, 80.0   # textbook glenohumeral axial rotation bounds (deg: ~95 external / ~80 internal)
_SH_ANGLES = np.radians(np.arange(0.0, 360.0, 10.0))
_SH_COS, _SH_SIN = np.cos(_SH_ANGLES)[:, None], np.sin(_SH_ANGLES)[:, None]


def _sh_rot_deg(ua, fa):
    """Humeral axial rotation (deg) for unit upper arm ua and forearm fa [..., 3] in right-mirrored chest frame."""
    elev = np.degrees(np.arccos(np.clip(-ua[..., 2], -1.0, 1.0)))
    def _tw(rest, ref):
        ax = np.cross(rest, ua)
        s = np.linalg.norm(ax, axis=-1, keepdims=True)
        c = (ua * rest).sum(-1, keepdims=True)
        k = ax / np.maximum(s, 1e-9)
        r = ref * c + np.cross(k, ref) * s + k * (k * ref).sum(-1, keepdims=True) * (1.0 - c)
        fp = fa - ua * (ua * fa).sum(-1, keepdims=True)
        fp = fp / np.maximum(np.linalg.norm(fp, axis=-1, keepdims=True), 1e-9)
        return -np.degrees(np.arctan2((np.cross(r, fp) * ua).sum(-1), (r * fp).sum(-1)))
    return np.where(elev < 100.0, _tw(np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])),
                    _tw(np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0])))


def _sh_rot_deg_scalar(ux, uy, uz, fx, fy, fz):
    """Fast scalar humeral axial rotation (deg) for unit upper arm u and forearm f in right-mirrored chest frame."""
    c_elev = max(-1.0, min(1.0, -uz))
    if c_elev > -0.17364817766693033:  # elev < 100 deg: rest=(0,0,-1), ref=(1,0,0)
        ax, ay, az = uy, -ux, 0.0
        c, rx0 = -uz, 1.0
    else:                               # elev >= 100 deg: rest=(0,0,1), ref=(-1,0,0)
        ax, ay, az = -uy, ux, 0.0
        c, rx0 = uz, -1.0
    s = math.sqrt(ax * ax + ay * ay)
    if s > 1e-9:
        inv_s = 1.0 / s
        kx, ky = ax * inv_s, ay * inv_s
        k_dot_r = kx * rx0
        omc = 1.0 - c
        rx = rx0 * c + kx * k_dot_r * omc
        ry = ky * k_dot_r * omc
        rz = -ky * rx0 * s
    else:
        rx, ry, rz = rx0 * c, 0.0, 0.0
    udotf = ux * fx + uy * fy + uz * fz
    fpx, fpy, fpz = fx - ux * udotf, fy - uy * udotf, fz - uz * udotf
    fn = math.sqrt(fpx * fpx + fpy * fpy + fpz * fpz)
    if fn > 1e-9:
        inv_f = 1.0 / fn
        fpx, fpy, fpz = fpx * inv_f, fpy * inv_f, fpz * inv_f
    cx = ry * fpz - rz * fpy
    cy = rz * fpx - rx * fpz
    cz = rx * fpy - ry * fpx
    return -math.degrees(math.atan2(cx * ux + cy * uy + cz * uz, rx * fpx + ry * fpy + rz * fpz))


def _rot_for_dir(j, sh, wr, side, B, axis, along, h, e):
    """Fast scalar humeral axial rotation (deg) for candidate swivel direction e."""
    sy = 1.0 if side == "r" else -1.0
    sh_p, wr_p = j[sh], j[wr]
    elx = sh_p[0] + axis[0] * along + e[0] * h
    ely = sh_p[1] + axis[1] * along + e[1] * h
    elz = sh_p[2] + axis[2] * along + e[2] * h
    dux, duy, duz = elx - sh_p[0], ely - sh_p[1], elz - sh_p[2]
    dfx, dfy, dfz = wr_p[0] - elx, wr_p[1] - ely, wr_p[2] - elz
    un = math.sqrt(dux * dux + duy * duy + duz * duz) or 1e-9
    fn = math.sqrt(dfx * dfx + dfy * dfy + dfz * dfz) or 1e-9
    dux, duy, duz = dux / un, duy / un, duz / un
    dfx, dfy, dfz = dfx / fn, dfy / fn, dfz / fn
    b0, b1, b2 = B[0], B[1], B[2]
    return _sh_rot_deg_scalar(
        b0[0] * dux + b0[1] * duy + b0[2] * duz,
        (b1[0] * dux + b1[1] * duy + b1[2] * duz) * sy,
        b2[0] * dux + b2[1] * duy + b2[2] * duz,
        b0[0] * dfx + b0[1] * dfy + b0[2] * dfz,
        (b1[0] * dfx + b1[1] * dfy + b1[2] * dfz) * sy,
        b2[0] * dfx + b2[1] * dfy + b2[2] * dfz,
    )


def _cap_sh_rot(j, sh, wr, side, B, axis, along, h, e, cap, heights, pid):
    """Keep elbow swivel e inside human glenohumeral rotation limits without moving shoulder or wrist."""
    rot0 = _rot_for_dir(j, sh, wr, side, B, axis, along, h, e)
    if _SH_ROT_LO <= rot0 <= _SH_ROT_HI:
        return e
    sy = 1.0 if side == "r" else -1.0
    sh_p, wr_p = j[sh], j[wr]
    flip = np.array([1.0, sy, 1.0])
    el0 = sh_p + axis * along + e * h
    # Sample the full swivel circle around axis and pick the closest anatomical direction.
    v = np.cross(axis, e)
    cand = e * _SH_COS + v * _SH_SIN                                # [36, 3]
    els = sh_p + axis * along + cand * h                            # [36, 3]
    ua = (els - sh_p)
    ua = (ua / np.maximum(np.linalg.norm(ua, axis=-1, keepdims=True), 1e-9)) @ B.T * flip
    fa = (wr_p - els)
    fa = (fa / np.maximum(np.linalg.norm(fa, axis=-1, keepdims=True), 1e-9)) @ B.T * flip
    rots = _sh_rot_deg(ua, fa)
    ok = (rots >= _SH_ROT_LO + 3.0) & (rots <= _SH_ROT_HI - 3.0)
    if cap is not None:
        out_dir = B[1] * (-sy)
        ok_cap = ok & ((cand @ cap[0]) <= cap[2] + 0.02) & ((cand @ out_dir) <= 0.9781476)
        if ok_cap.any():
            ok = ok_cap
        else:
            ok_cap = ok & ((cand @ cap[0]) <= cap[2] + 0.02)
            if ok_cap.any():
                ok = ok_cap
    if not ok.any():
        # Closest to the valid band if the wrist target itself is extreme
        exc = np.maximum(0.0, np.maximum(_SH_ROT_LO - rots, rots - _SH_ROT_HI))
        k_best = int(np.argmin(exc))
        if heights is not None and pid in heights:
            d0 = torso_depth(j[None], _arm_points(sh_p[None], el0[None], wr_p[None]), _ARM_RADII, heights[pid]).max()
            d1 = torso_depth(j[None], _arm_points(sh_p[None], els[k_best:k_best + 1], wr_p[None]), _ARM_RADII, heights[pid]).max()
            if d1 > max(0.012, d0 + 0.003):
                return e
        return cand[k_best]
    idxs = np.flatnonzero(ok)
    if heights is not None and pid in heights:
        d0 = torso_depth(j[None], _arm_points(sh_p[None], el0[None], wr_p[None]), _ARM_RADII, heights[pid]).max()
        ds = np.array([torso_depth(j[None], _arm_points(sh_p[None], els[k:k + 1], wr_p[None]), _ARM_RADII, heights[pid]).max() for k in idxs])
        clear = ds <= max(0.012, d0 + 0.003)
        if not clear.any():
            return e
        idxs = idxs[clear]
    dots = cand[idxs] @ e
    return cand[int(idxs[int(np.argmax(dots))])]


def _cap_flare(e, o, w, c, pref):
    """Rotate unit elbow direction e (perpendicular to the arm axis) so e . o <= c; o, w span that plane
    (o = outward, w = axis x o). Keeps e's side of o; pref picks the side when e points straight out."""
    x, y = float(e @ o), float(e @ w)
    if x <= c:
        return e
    py = float(pref @ w)
    sgn = np.sign(y) if abs(y) > 0.35 or abs(py) < 1e-3 else np.sign(py)
    return o * c + w * (sgn * np.sqrt(max(0.0, 1 - c * c)))


def steady_elbows(frames, fps, cap_flare=True, heights=None):
    """Final elbow pass over the finished frames (after mocap capture), per person and arm.

    The elbow may only turn about the shoulder->wrist line (wrist, hand and bone lengths stay exact):
    - with the hand at chest height or above, its outward flare is capped (80 deg out, 60 deg overhead: shooting /
      layup form keeps the elbow forward, under the ball; captured and pole-vector elbows flared 90-150 deg out);
    - its swivel changes at most ELBOW_TURN_RATE between frames (pole-vector IK flipped elbows 60-115 deg in one
      frame when the arm nearly straightened);
    - with heights ({pid: m}), the turn limit never puts back into the trunk an elbow the clearing passes took out
      of it (their turns are eased already; a swing of the whole arm changes the turning axis, which read as a
      fast turn here)."""
    if not frames:
        return
    lim, n_people = ELBOW_TURN_RATE / fps, len(frames[0]["joints"])
    for pid in range(n_people):
        prev = {"l": None, "r": None}
        for frame in frames:
            j = frame["joints"][pid]
            if frame.get("cut"):
                prev = {"l": None, "r": None}
            up = unit(j[J["neck"]] - j[J["pelvis"]])
            left = j[J["l_shoulder"]] - j[J["r_shoulder"]]
            left = unit(left - up * float(left @ up))
            fwd = np.cross(left, up)
            for side, sgn in (("l", 1.0), ("r", -1.0)):
                sh, el, wr = J[f"{side}_shoulder"], J[f"{side}_elbow"], J[f"{side}_wrist"]
                axis = j[wr] - j[sh]
                if np.linalg.norm(axis) < 1e-6:
                    continue
                axis = unit(axis)
                off = j[el] - j[sh]
                along = float(off @ axis)
                perp = off - axis * along
                h = float(np.linalg.norm(perp))
                flex_cos = float(unit(j[el] - j[sh]) @ unit(j[wr] - j[el]))
                if h < 1e-4 or flex_cos > 0.9781476:
                    prev[side] = None
                    continue
                e = perp / h
                elev = float(axis @ up)
                # flare = how far the elbow points out of the body: asin(elbow dir . outward). Continuous for every
                # arm direction (an "elbow down" reference flips 180 deg as the arm passes overhead).
                # No limit with the hand low (arm hanging / swinging); at most ~80 deg out with the hand at chest /
                # shoulder height; ~60 deg with the hand overhead
                cap = None
                if cap_flare and elev > -0.58:
                    cap = (np.pi / 2 + (_MID_MAX_OUT - np.pi / 2) * float(smooth((elev + 0.58) / 0.20))
                           + (_RAISED_MAX_OUT - _MID_MAX_OUT) * float(smooth((elev + 0.10) / 0.50)))
                    o = left * sgn
                    o = o - axis * float(o @ axis)
                    on = float(np.linalg.norm(o))
                    cap = (o / on, np.cross(axis, o / on), np.sin(cap) / on) if on > np.sin(cap) else None
                B = np.stack([fwd, left, up])                      # chest frame rows
                pref = fwd - up if prev[side] is None else B.T @ prev[side]   # side to keep: last frame's
                e = _cap_sh_rot(j, sh, wr, side, B, axis, along, h, e, cap, heights, pid)
                if cap is not None:
                    e = _cap_flare(e, *cap, pref)
                if prev[side] is not None:
                    p = B.T @ prev[side]
                    p = p - axis * float(p @ axis)
                    if np.linalg.norm(p) > 1e-3:
                        p = unit(p)
                        turn = float(np.arctan2(np.cross(p, e) @ axis, p @ e))
                        act_name = frame["action"][pid] if pid < len(frame.get("action", ())) else ""
                        if elev < 0.0 and abs(turn) > np.pi * 0.35:
                            mid = p * np.cos(0.5 * turn) + np.cross(axis, p) * np.sin(0.5 * turn)
                            r_mid = _rot_for_dir(j, sh, wr, side, B, axis, along, h, mid)
                            if r_mid < _SH_ROT_LO - 5.0 or r_mid > _SH_ROT_HI + 5.0:
                                r_opp = _rot_for_dir(j, sh, wr, side, B, axis, along, h, -mid)
                                if (_SH_ROT_LO - 5.0 <= r_opp <= _SH_ROT_HI + 5.0
                                        and (cap is None or float((-mid) @ cap[0]) <= cap[2] + 0.02)):
                                    turn -= np.copysign(2.0 * np.pi, turn)
                        elif abs(turn) > np.pi * 0.5 and act_name in DRIBBLES and elev < -0.82 and float(axis @ fwd) > -0.25:
                            mid = p * np.cos(0.5 * turn) + np.cross(axis, p) * np.sin(0.5 * turn)
                            if float(mid @ (left * sgn)) < -0.15:
                                turn -= np.copysign(2.0 * np.pi, turn)
                        lim_eff = min(np.radians(28.0), 2.0 * lim) if flex_cos > 0.955 else lim
                        if abs(turn) > lim_eff:
                            a = np.copysign(lim_eff, turn)
                            e_lim = p * np.cos(a) + np.cross(axis, p) * np.sin(a)
                            h_chk = heights[pid] if (heights is not None and pid in heights) else 1.95
                            dl, do = (torso_depth(j[None], _arm_points(j[sh][None], (j[sh] + axis * along + x * h)[None], j[wr][None]),
                                                  _ARM_RADII, h_chk).max() for x in (e_lim, e))
                            if dl > 0.006 and do < dl - 0.005:
                                # up to 28 deg/frame (strictly under the 30 deg flip gate) toward the clear elbow
                                a = np.copysign(min(abs(turn), min(np.radians(28.0), 2.0 * lim)), turn)
                                e = p * np.cos(a) + np.cross(axis, p) * np.sin(a)
                            else:
                                e = e_lim
                    if cap is not None:
                        e_cap = _cap_flare(e, *cap, pref)          # the flare cap wins over the turn rate ...
                        if heights is not None and pid in heights:  # ... unless it puts the elbow into the trunk
                            dc, do = (torso_depth(j[None], _arm_points(j[sh][None], (j[sh] + axis * along + x * h)[None], j[wr][None]),
                                                  _ARM_RADII, heights[pid]).max() for x in (e_cap, e))
                            e = e if (dc > 0.006 and do < dc - 0.005) else e_cap
                        else:
                            e = e_cap
                j[el] = j[sh] + axis * along + e * h
                prev[side] = B @ e


# Torso of the rendered (MPFB) bodies around the pelvis->neck line, in units of body height, fitted to posed meshes of
# 13 players (98th percentile of trunk-weighted vertices): (fraction of pelvis->neck, half width, front, back). The
# trunk sits forward of the joint line (front ~0.08 H, back ~0.04-0.05 H).
TORSO_PROFILE = np.array([(0.00, 0.070, 0.074, 0.040), (0.27, 0.084, 0.075, 0.036), (0.47, 0.087, 0.078, 0.047),
                          (0.67, 0.077, 0.082, 0.052), (0.90, 0.066, 0.074, 0.048), (1.00, 0.050, 0.060, 0.040)])
UPPER_ARM_R, FOREARM_R = 0.024, 0.019   # limb radii, x body height
_ARM_SAMPLES = ((0.55, UPPER_ARM_R), (0.8, UPPER_ARM_R), (1.0, 0.021), (1.25, FOREARM_R), (1.5, FOREARM_R),
                (1.75, FOREARM_R))      # 0-1 shoulder->elbow, 1-2 elbow->wrist
_ARM_RADII = np.array([r for _, r in _ARM_SAMPLES])
CLEAR_RAMP_S = 0.12                     # s to ease an elbow correction in and out
CLEAR_BALL_SPEED = 0.6   # m/s: fastest the held-ball push may move the ball (and the hands on it) against the body


def _torso_ellipse(joints, points, radius, height):
    """Points in the torso frame: (a = fraction along pelvis->neck, x, y, half width, half depth, centre y, frame)."""
    pel, neck = joints[..., J["pelvis"], :], joints[..., J["neck"], :]
    up = neck - pel
    L = np.linalg.norm(up, axis=-1, keepdims=True)
    up = up / np.maximum(L, 1e-9)
    lr = joints[..., J["l_shoulder"], :] - joints[..., J["r_shoulder"], :]
    lr = lr - up * np.sum(lr * up, -1, keepdims=True)
    lr = lr / np.maximum(np.linalg.norm(lr, axis=-1, keepdims=True), 1e-9)
    fw = np.cross(lr, up)
    d = points - pel[..., None, :]
    a = np.sum(d * up[..., None, :], -1) / L
    x, y = np.sum(d * lr[..., None, :], -1), np.sum(d * fw[..., None, :], -1)
    Hh = np.asarray(height, float)[..., None] if np.ndim(height) else float(height)
    prof = [np.interp(a, TORSO_PROFILE[:, 0], TORSO_PROFILE[:, k]) * Hh for k in (1, 2, 3)]
    rad = np.asarray(radius, float) * Hh
    hw, hd = prof[0] + rad, 0.5 * (prof[1] + prof[2]) + rad
    yc = 0.5 * (prof[1] - prof[2])
    return a, x, y, hw, hd, yc, (lr, fw)


def torso_depth(joints, points, radius, height):
    """How far (m) each point's limb surface (radius x height) reaches into the owner's torso; 0 outside.
    joints [..., 29, 3], points [..., K, 3], radius [K] or scalar, height scalar or [...]."""
    a, x, y, hw, hd, yc, _ = _torso_ellipse(joints, points, radius, height)
    r = np.sqrt((x / hw) ** 2 + ((y - yc) / hd) ** 2)
    inside = (a > -0.05) & (a < 1.0) & (r < 1.0)
    return np.where(inside, (1.0 - r) * np.minimum(hw, hd), 0.0)


def torso_push(joints, points, radius, height, margin=0.004):
    """Smallest horizontal (in the torso cross-section) move [..., K, 3] that takes each point's limb surface out of
    the torso, radially from the ellipse centre; zero for points already outside."""
    a, x, y, hw, hd, yc, (lr, fw) = _torso_ellipse(joints, points, radius, height)
    r = np.sqrt((x / hw) ** 2 + ((y - yc) / hd) ** 2)
    inside = (a > -0.05) & (a < 1.0) & (r < 1.0)
    scale = np.where(inside, (1.0 + margin / np.minimum(hw, hd)) / np.maximum(r, 0.15) - 1.0, 0.0)
    dx, dy = x * scale, (y - yc) * scale
    return dx[..., None] * lr[..., None, :] + dy[..., None] * fw[..., None, :]


def _arm_points(sh, el, wr):
    return np.stack([sh + (el - sh) * t if t <= 1 else el + (wr - el) * (t - 1) for t, _ in _ARM_SAMPLES], -2)


def _ramped(need, bad, seg, ramp):
    """need [T, D] corrections on the bad frames -> eased in / out over ramp frames (largest one wins per frame)."""
    T, out = len(need), np.zeros_like(need)
    best = np.zeros(T)
    for i in np.flatnonzero(bad):
        w = np.arange(max(0, i - ramp), min(T, i + ramp + 1))
        w = w[seg[w] == seg[i]]
        u = np.clip(np.abs(w - i) / ramp, 0.0, 1.0)
        k = 1.0 - u * u * (3.0 - 2.0 * u)
        mag = k * np.linalg.norm(need[i])
        take = mag > best[w]
        out[w[take]], best[w[take]] = need[i] * k[take, None], mag[take]
    return out


def _push_hand(P, side, H, holding, ball, seg, ramp, tol):
    """A free hand (not on the ball) inside the trunk -- a catch reaching across the belly -- moves out to the
    surface with its wrist; the elbow is re-solved toward its old side, bone lengths kept."""
    wr, hd = P[:, J[f"{side}_wrist"]], P[:, J[f"{side}_hand"]]
    on_ball = holding & (np.linalg.norm(hd - ball, axis=-1) < 0.25)
    pts = np.stack([wr, hd], 1)
    move = torso_push(P, pts, np.array([0.016, 0.012]), H)
    need = move[np.arange(len(P)), np.linalg.norm(move, axis=-1).argmax(-1)]
    need = need + _reach_forward(P, side, H, wr + need, ~on_ball)
    bad = (np.linalg.norm(need, axis=-1) > tol) & ~on_ball
    if not bad.any():
        return
    B = _torso_basis(P)                                                  # ease in torso-local coordinates
    d = np.einsum("tji,tj->ti", B, _ramped(np.einsum("tij,tj->ti", B, need) * bad[:, None], bad, seg, ramp))
    d[on_ball] = 0.0      # the ease must not spill onto a hand already on the ball (it pushed the hand into the ball)
    _move_hand(P, side, d, np.flatnonzero(np.linalg.norm(d, axis=-1) > 1e-5))


def _torso_basis(P):
    up = P[:, J["neck"]] - P[:, J["pelvis"]]
    up = up / np.linalg.norm(up, axis=-1, keepdims=True)
    lr = P[:, J["l_shoulder"]] - P[:, J["r_shoulder"]]
    lr = lr - up * np.sum(lr * up, -1, keepdims=True)
    lr = lr / np.linalg.norm(lr, axis=-1, keepdims=True)
    return np.stack([lr, np.cross(lr, up), up], 1)                       # rows, per frame


def _reach_forward(P, side, H, target, bad, max_steps=8, r_pad=0.018):
    """Forward shift [T, 3] (torso front) that keeps the shoulder->target line, near the shoulder, out of the trunk:
    an arm reaching across the body cannot be cleared by turning the elbow, the hand has to come out in front."""
    sh = P[:, J[f"{side}_shoulder"]]
    fw = _torso_basis(P)[:, 1]
    out = np.zeros_like(target)
    for t in np.flatnonzero(bad):
        for k in range(max_steps):
            w = target[t] + fw[t] * (0.02 * k)
            line = sh[t] + (w - sh[t])[None] * np.array([[0.25], [0.4], [0.55], [0.75]])
            if torso_depth(P[t:t + 1], line[None], UPPER_ARM_R + r_pad, H).max() <= 0.006:
                break
        out[t] = fw[t] * (0.02 * k)
    return out


def _min_rotation(a, b):
    """Rotation matrix taking unit vector a onto unit vector b by the smallest angle."""
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:
        return -np.eye(3)
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def _move_hand(P, side, d, frames_idx):
    """Shift wrist + hand by d [T, 3] on the given frames; re-solve the elbow toward its old side."""
    sh, el, wr, hd = (P[:, J[f"{side}_{k}"]] for k in ("shoulder", "elbow", "wrist", "hand"))
    lu, lf = np.linalg.norm(el - sh, axis=-1), np.linalg.norm(wr - el, axis=-1)
    for t in frames_idx:
        # keep the elbow's turn about the arm line: carry its old offset along with the smallest rotation taking the
        # old shoulder->wrist line onto the new one (projecting the old elbow flipped near-straight arms; the old
        # line's offset swung folded ones round)
        ue, a0, a1 = el[t] - sh[t], unit(wr[t] - sh[t]), unit(wr[t] + d[t] - sh[t])
        off = ue - a0 * float(ue @ a0)
        pole = _min_rotation(a0, a1) @ (off if np.linalg.norm(off) > 1e-4 else ue)
        elbow, wrist = arm_ik(sh[t], wr[t] + d[t], lu[t], lf[t], unit(pole))
        P[t, J[f"{side}_hand"]] = hd[t] + (wrist - wr[t])
        P[t, J[f"{side}_elbow"]], P[t, J[f"{side}_wrist"]] = elbow, wrist


def _sync_ball_vel(frames, before, after, fps):
    """A pass moved ball_pos from `before` to `after` ([T, 3]); add the offset's rate of change (backward difference,
    the sim's carried-ball convention) to ball_vel between consecutive frames of one uncut carried run (same holder,
    held or dribbled). Frames with an unchanged offset are left bit-identical."""
    off = np.asarray(after, float) - np.asarray(before, float)
    if len(frames) < 2 or not off.any():
        return
    state = [f.get("ball_state", "held") for f in frames]
    holder = [f.get("ball_holder", -1) for f in frames]
    for i in range(1, len(frames)):
        dv = (off[i] - off[i - 1]) * fps
        f = frames[i]
        if ("ball_vel" not in f or not dv.any() or f.get("cut") or holder[i] != holder[i - 1]
                or state[i] not in ("held", "dribble") or state[i - 1] not in ("held", "dribble")):
            continue
        vel = np.asarray(f["ball_vel"])
        f["ball_vel"] = (vel.astype(float) + dv).astype(vel.dtype)


def _push_ball(P, H, holding, carried, ball, seg, ramp, tol, fps):
    """A held ball inside its holder's trunk (caught into the chest, carried across the belly) moves out with the
    hands on it, far enough forward that the arms reaching it stay out too."""
    need = _body_push(P, H, ball[:, None], np.array([0.12]))[1][:, 0]      # trunk, thighs and calves (a ball held low)
    for side in ("l", "r"):
        on = holding & (np.linalg.norm(P[:, J[f"{side}_hand"]] - ball, axis=-1) < 0.25)
        fwd = _reach_forward(P, side, H, P[:, J[f"{side}_wrist"]] + need, on)
        need = need + fwd
    bad = holding & (np.linalg.norm(need, axis=-1) > tol)
    if not bad.any():
        return
    B = _torso_basis(P)
    d = np.einsum("tji,tj->ti", B, _ramped(np.einsum("tij,tj->ti", B, need) * bad[:, None], bad, seg, ramp))
    # only while held. Where the ball's path runs on into the held episode (a dribble pickup, a handoff) and always into
    # the release, the push eases in / out from zero and moves no faster than CLEAR_BALL_SPEED against the body (a
    # gather at a run already moves the ball ~0.2 m a frame); a ball caught out of the air already jumps onto the
    # catch point, which is moved out of the chest at once. The free ball keeps its exact flight.
    T = len(P)
    same = np.r_[False, seg[1:] == seg[:-1]]                       # same[t]: frames t-1 and t are continuous
    starts = np.flatnonzero(holding & ~(np.r_[False, holding[:-1]] & same))
    w, g = np.zeros(T), np.linalg.norm(d, axis=-1)
    s = CLEAR_BALL_SPEED / fps
    for t0 in starts:
        t1 = t0
        while t1 + 1 < T and holding[t1 + 1] and same[t1 + 1]:
            t1 += 1
        k = np.arange(t0, t1 + 1)
        soft_in = t0 > 0 and same[t0] and carried[t0 - 1]
        soft_out = t1 + 1 < T and same[t1 + 1]
        u = np.minimum((k - t0) / ramp if soft_in else np.inf, (t1 - k) / ramp if soft_out else np.inf)
        u = np.clip(u, 0.0, 1.0)
        e = g[k] * u * u * (3.0 - 2.0 * u)
        if soft_in:
            e[0] = min(e[0], s)
        for i in range(1, len(k)):
            e[i] = min(e[i], e[i - 1] + s)
        if soft_out:
            e[-1] = min(e[-1], s)
        for i in range(len(k) - 2, -1, -1):
            e[i] = min(e[i], e[i + 1] + s)
        w[k] = e / np.maximum(g[k], 1e-9)
    d = d * w[:, None]
    act = np.flatnonzero(np.linalg.norm(d, axis=-1) > 1e-5)
    for side in ("l", "r"):
        # hands on the ball (within 25 cm, as in _push_hand) follow it fully, fading out by 40 cm (a hard cut-off made
        # hands jump)
        u = np.clip((0.40 - np.linalg.norm(P[:, J[f"{side}_hand"]] - ball, axis=-1)) / 0.15, 0, 1)
        follow = (u * u * (3.0 - 2.0 * u))[:, None]
        _move_hand(P, side, d * follow, act[follow[act, 0] > 1e-3])
    ball[act] += d[act]



def _hinge_turn(a, m, b, depth_fn, depth0, bad, seg, rate, tol, angles=np.radians(np.arange(5, 181, 5))):
    """Turn the middle joint m of the chain a-m-b about the a->b line (a, b and both bone lengths stay exact) by the
    smallest angle that brings depth_fn(m') to tol on the bad frames, keeping one turning direction per episode and
    easing in / out no faster than rate per frame (a steeper ramp flipped elbows). Returns the new m [T, 3]."""
    T = len(m)
    if not bad.any():
        return m
    axis = b - a
    axis = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-9)
    off = m - a
    along = np.sum(off * axis, -1, keepdims=True)
    perp = off - axis * along
    ortho = np.cross(axis, perp)
    need = np.zeros((2, T))                          # smallest clearing angle, +/- turn
    cost = np.zeros((2, T))                          # selection cost (+pi when a direction cannot clear)
    for k, sgn in enumerate((1.0, -1.0)):
        best, left = np.full(T, np.nan), bad.copy()
        low, low_ang = depth0.copy(), np.zeros(T)
        for ang in angles:
            if not left.any():
                break
            e = a + axis * along + perp * np.cos(ang) + ortho * (sgn * np.sin(ang))
            dd = depth_fn(e)
            better = left & (dd < low - 0.002)
            low[better], low_ang[better] = dd[better], ang
            hit = left & (dd <= tol)
            best[hit], left = ang, left & ~hit
        # cannot clear: the least-buried turn, only if it at least halves the overlap
        halved = low < 0.5 * depth0
        best[left] = np.where(halved[left], low_ang[left], 0.0)
        need[k] = np.where(bad, best, 0.0)
        cost[k] = np.where(bad, np.where(left & ~halved, np.pi, best), 0.0)
    # one turning direction per episode (gaps under two ramps join), the cheaper one over the episode
    idx = np.flatnonzero(bad)
    episodes, start = [], idx[0]
    for i0, i1 in zip(idx, idx[1:]):
        if i1 - i0 > 2 * int(np.ceil(np.pi / rate)) or seg[i1] != seg[i0]:
            episodes.append((start, i0)); start = i1
    episodes.append((start, idx[-1]))
    turn = np.zeros(T)
    for e0, e1 in episodes:
        k = int(cost[1, e0:e1 + 1].sum() < cost[0, e0:e1 + 1].sum())
        sgn = (1.0, -1.0)[k]
        for i in range(e0, e1 + 1):
            if not bad[i]:
                continue
            reach = int(np.ceil(need[k, i] / rate)) + 1
            w = np.arange(max(0, i - reach), min(T, i + reach + 1))
            w = w[seg[w] == seg[i]]
            env = np.maximum(need[k, i] - rate * np.abs(w - i), 0.0)
            cur = turn[w]
            turn[w] = np.where(env > np.abs(cur), sgn * env, cur)
    act = np.abs(turn) > 1e-4
    out = m.copy()
    c, s_ = np.cos(turn)[act, None], np.sin(turn)[act, None]
    out[act] = a[act] + axis[act] * along[act] + perp[act] * c + ortho[act] * s_
    return out



def _swing_arm_generic(P, side, dep, push, depth_fn, free, seg, rate, tol, max_angle=np.radians(55.0),
                       cand_dirs=None, own_depth_fn=None, bad_tol=None, up_vec=None):
    """Last resort for a free arm still inside an obstacle (own trunk, another player's trunk/head, or the ball):
    swing the whole free arm about the shoulder away from the obstacle by the smallest angle that clears it without
    burying the arm in its own trunk or flipping the elbow overhead."""
    sh, el, wr, hd = (P[:, J[f"{side}_{k}"]] for k in ("shoulder", "elbow", "wrist", "hand"))
    dep0 = dep.max(-1)
    bad = (dep0 > (tol if bad_tol is None else bad_tol)) & free
    if not bad.any():
        return
    T = len(P)
    k = dep.argmax(-1)
    pvec = push[np.arange(T), k]
    arm = unit(wr - sh)
    bi = np.flatnonzero(bad)
    own0 = own_depth_fn(bi, sh[bi], el[bi], wr[bi]) if own_depth_fn is not None else np.zeros(len(bi))
    el_above0 = np.sum((el[bi] - wr[bi]) * up_vec[bi], axis=-1) if up_vec is not None else np.zeros(len(bi))
    dirs_list = [pvec[bi]] + ([d[bi] for d in cand_dirs] if cand_dirs is not None else [])
    best_need = np.zeros(len(bi))
    best_axis = np.zeros((len(bi), 3))
    best_score = np.full(len(bi), np.inf)  # prefer clearing with smallest angle; else smallest residual depth
    for dvec in dirs_list:
        ax = np.cross(arm[bi], dvec)
        an = np.linalg.norm(ax, axis=-1, keepdims=True)
        valid = an[:, 0] > 1e-6
        if not valid.any():
            continue
        ax = np.where(valid[:, None], ax / np.maximum(an, 1e-9), np.array([1.0, 0.0, 0.0]))
        def _rot(angle):
            R = _rotvec(ax * angle[:, None])
            return [sh[bi] + np.einsum("tij,tj->ti", R, x[bi] - sh[bi]) for x in (el, wr, hd)]
        lo, hi = np.zeros(len(bi)), np.full(len(bi), max_angle)
        for _ in range(9):
            mid = 0.5 * (lo + hi)
            e2, w2, _ = _rot(mid)
            d_m = depth_fn(bi, sh[bi], e2, w2)
            ok = d_m <= tol
            if own_depth_fn is not None:
                ok = ok & (own_depth_fn(bi, sh[bi], e2, w2) <= np.maximum(tol, own0 + 0.004))
            if up_vec is not None:
                ok = ok & (np.sum((e2 - w2) * up_vec[bi], axis=-1) <= np.maximum(0.10, el_above0 + 0.04))
            hi, lo = np.where(ok, mid, hi), np.where(ok, lo, mid)
        e_hi, w_hi, _ = _rot(hi)
        d_hi = depth_fn(bi, sh[bi], e_hi, w_hi)
        own_ok = np.ones(len(bi), bool) if own_depth_fn is None else (own_depth_fn(bi, sh[bi], e_hi, w_hi) <= np.maximum(tol, own0 + 0.004))
        pose_ok = np.ones(len(bi), bool) if up_vec is None else (np.sum((e_hi - w_hi) * up_vec[bi], axis=-1) <= np.maximum(0.10, el_above0 + 0.04))
        improved = valid & own_ok & pose_ok & (d_hi < dep0[bi] - 0.008)
        # Score: cleared frames score angle (0..1 rad), uncleared frames score 10 + residual depth
        score = np.where(d_hi <= tol, hi, 10.0 + d_hi)
        take = improved & (score < best_score)
        best_score = np.where(take, score, best_score)
        best_need = np.where(take, hi, best_need)
        best_axis = np.where(take[:, None], ax, best_axis)
    need = np.zeros(T)
    axes = np.zeros((T, 3))
    need[bi] = best_need
    axes[bi] = best_axis
    env, src = np.zeros(T), np.full(T, -1)
    for i in bi:
        if need[i] <= 1e-4:
            continue
        reach = int(np.ceil(need[i] / rate)) + 1
        w = np.arange(max(0, i - reach), min(T, i + reach + 1))
        w = w[(seg[w] == seg[i]) & free[w]]
        e = need[i] - rate * np.abs(w - i)
        take = e > env[w]
        env[w[take]], src[w[take]] = e[take], i
    act = np.flatnonzero(env > 1e-4)
    if not len(act):
        return
    R = _rotvec(axes[src[act]] * env[act, None])
    ne = sh[act] + np.einsum("tij,tj->ti", R, el[act] - sh[act])
    nw = sh[act] + np.einsum("tij,tj->ti", R, wr[act] - sh[act])
    nh = sh[act] + np.einsum("tij,tj->ti", R, hd[act] - sh[act])
    P[act, J[f"{side}_elbow"]], P[act, J[f"{side}_wrist"]], P[act, J[f"{side}_hand"]] = ne, nw, nh


def _swing_arm(P, side, H, depth_fn, free, seg, rate, tol, max_angle=np.radians(75.0)):
    """Last resort for an arm still inside its own trunk."""
    sh, el, wr = (P[:, J[f"{side}_{k}"]] for k in ("shoulder", "elbow", "wrist"))
    rad = np.array([r for _, r in _ARM_SAMPLES])
    pts = _arm_points(sh, el, wr)
    dep = torso_depth(P, pts, rad, H)
    push = torso_push(P, pts, rad, H)
    B_p = _torso_basis(P)
    out_dir = B_p[:, 0] if side == "l" else -B_p[:, 0]
    _swing_arm_generic(P, side, dep, push, depth_fn, free, seg, rate, tol, max_angle=max_angle,
                       cand_dirs=(out_dir, B_p[:, 1]))


def _rotvec(v):
    """Rotation matrices [N, 3, 3] from rotation vectors [N, 3] (Rodrigues)."""
    th = np.linalg.norm(v, axis=-1)
    k = v / np.maximum(th, 1e-12)[:, None]
    K = np.zeros((len(v), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    return np.eye(3)[None] + s * K + (1 - c) * (K @ K)


def clear_torso(frames, people, fps, tol=0.006):
    """Arms, hands and the held ball out of each player's own trunk (TORSO_PROFILE). In order: a held ball inside the
    trunk moves out with the hands on it (_push_ball); a free hand inside it moves out to the surface (_push_hand);
    then where an upper arm or forearm still passes into the trunk, the elbow turns about the shoulder->wrist line
    (hands, wrists and bone lengths stay exact) by the smallest angle that clears it, one turning direction per
    episode, eased in and out no faster than the elbow turn-rate limit. Runs on exported frames only, so no game
    outcome changes."""
    if not frames:
        return
    jt = np.stack([f["joints"] for f in frames]).astype(float)       # [T, P, 29, 3]
    cuts = np.array([bool(f.get("cut")) for f in frames])
    seg = np.cumsum(cuts)
    T = len(frames)
    # a dribbled ball flies free between bounce and hand: only a held ball is moved with the hands
    holder = np.array([f.get("ball_holder", -1) if f.get("ball_state", "held") == "held" else -1 for f in frames])
    carried = np.array([f.get("ball_state", "held") in ("held", "dribble") for f in frames])   # ball path continuous
    ball = np.stack([np.asarray(f.get("ball_pos", (0.0, 0.0, -9.0)), float) for f in frames])
    ball0 = ball.copy()
    rad = np.array([r for _, r in _ARM_SAMPLES])
    ramp = max(1, int(round(CLEAR_RAMP_S * fps)))
    rate = 0.5 * ELBOW_TURN_RATE / fps   # half the limit: it adds to the elbow's own turning
    for person in people:
        pid, H = person.pid, float(person.body.height)
        if pid >= jt.shape[1]:
            continue
        P = jt[:, pid]
        _push_ball(P, H, holder == pid, carried, ball, seg, ramp, tol, fps)
        for side in ("l", "r"):
            _push_hand(P, side, H, holder == pid, ball, seg, ramp, tol)
            sh, el, wr = P[:, J[f"{side}_shoulder"]], P[:, J[f"{side}_elbow"]], P[:, J[f"{side}_wrist"]]
            depth0 = torso_depth(P, _arm_points(sh, el, wr), rad, H).max(-1)
            ua, fa = el - sh, wr - el
            flex = np.arccos(np.clip(np.sum(ua * fa, -1) / np.maximum(np.linalg.norm(ua, axis=-1) * np.linalg.norm(fa, axis=-1), 1e-9), -1, 1))
            # a near-straight arm hardly moves when turned; a tightly folded one (wrist by the shoulder) has a short,
            # fast-swinging turning axis and the whole arm would swing round
            bad = (depth0 > tol) & (flex > np.radians(22)) & (flex < np.radians(130))
            P[:, J[f"{side}_elbow"]] = _hinge_turn(sh, el, wr, lambda e: torso_depth(P, _arm_points(sh, e, wr), rad, H).max(-1),
                                                  depth0, bad, seg, rate, tol,
                                                  angles=np.radians(np.arange(5, 76, 5)))  # >75 deg flips the elbow upside down
            free = ~((holder == pid) & (np.linalg.norm(P[:, J[f"{side}_hand"]] - ball, axis=-1) < 0.25))
            _swing_arm(P, side, H, lambda idx, s_, e_, w_: torso_depth(P[idx], _arm_points(s_, e_, w_), rad, H).max(-1),
                       free, seg, 0.5 * rate, tol)     # the whole arm (and hand) moves: half the elbow-turn ease
    for i, frame in enumerate(frames):
        frame["joints"] = jt[i].astype(frame["joints"].dtype)
        if "ball_pos" in frame:
            frame["ball_pos"] = ball[i].astype(np.asarray(frame["ball_pos"]).dtype)
    _sync_ball_vel(frames, ball0, ball, fps)



# Head and leg radii, x body height, from the rendered (MPFB) meshes: median distance of each bone's vertices from
# the sim's joint line, by position along it (fitted with export_bodies.py on two full clips). The thigh is thick
# near the hip (hanging hands sank into it).
HEAD_R = 0.054
THIGH_PROFILE = np.array([(0.0, 0.044), (0.25, 0.050), (0.45, 0.045), (0.65, 0.036), (0.9, 0.029), (1.0, 0.026)])
CALF_PROFILE = np.array([(0.0, 0.029), (0.3, 0.030), (0.55, 0.024), (0.75, 0.019), (0.9, 0.016), (1.0, 0.016)])
THIGH_R, CALF_R = 0.040, 0.024        # leg sample radii (the profiles' means)
_LEG_SAMPLES = ((0.3, THIGH_R), (0.55, THIGH_R), (0.8, THIGH_R), (1.0, 0.026), (1.25, CALF_R), (1.5, CALF_R),
                (1.75, CALF_R))        # 0-1 hip->knee, 1-2 knee->ankle
NEAR_M = 1.6                           # players whose pelvises are this close are checked against each other


def _leg_points(hip, knee, ankle):
    return np.stack([hip + (knee - hip) * t if t <= 1 else knee + (ankle - knee) * (t - 1) for t, _ in _LEG_SAMPLES], -2)


def _sphere_depth(pts, rad, centre, r):
    """pts [T, K, 3], rad [K] (m), centre [T, 3], r [T] or scalar (m) -> depth [T, K]."""
    return (rad + np.asarray(r)[..., None]) - np.linalg.norm(pts - centre[:, None], axis=-1)


def _capsule_depth(pts, rad, a, b, r, push=False):
    """pts [T, K, 3] with radii rad [K] (m) vs the segment a-b [T, 3] of radius r (m, or a (t, r x H) profile with
    r = (profile, H)) -> depth [T, K] (and the push out, radially from the segment, if push)."""
    ab = b - a
    t = np.clip(np.sum((pts - a[:, None]) * ab[:, None], -1) / np.maximum(np.sum(ab * ab, -1), 1e-9)[:, None], 0, 1)
    if isinstance(r, tuple):
        prof, H = r
        r = np.interp(t, prof[:, 0], prof[:, 1]) * np.asarray(H)[..., None]
    u = pts - (a[:, None] + ab[:, None] * t[..., None])
    dist = np.linalg.norm(u, axis=-1)
    d = (rad + r) - dist
    if not push:
        return d
    return d, u / np.maximum(dist, 1e-9)[..., None] * np.maximum(d, 0)[..., None]


def clear_contacts(frames, people, fps, ball_radius=0.1194, tol=0.008):
    """After clear_torso: limbs out of everything else they can pass through.
    Arms: a free hand inside another player's trunk or head, its own head or thighs, or the ball (not its holder's
    hands) moves out to the surface; an upper arm / forearm still inside turns its elbow about the shoulder->wrist line.
    Legs: a thigh / shin inside the other leg or a nearby player's legs / trunk turns its knee about the hip->ankle
    line, at most 30 deg (hip, ankle and foot stay put, so no skating). Exported frames only, as clear_torso."""
    if not frames:
        return
    jt = np.stack([f["joints"] for f in frames]).astype(float)
    T, Pn = jt.shape[:2]
    seg = np.cumsum([bool(f.get("cut")) for f in frames])
    holder = np.array([f.get("ball_holder", -1) for f in frames])
    is_drib = np.array([f.get("ball_state") == "dribble" for f in frames])
    ball = np.stack([np.asarray(f.get("ball_pos", (0.0, 0.0, -9.0)), float) for f in frames])
    RB = float(ball_radius)
    Hs = {p.pid: float(p.body.height) for p in people if p.pid < Pn}
    pel = jt[:, :, J["pelvis"], :2]
    rate = 0.5 * ELBOW_TURN_RATE / fps
    ramp = max(1, int(round(CLEAR_RAMP_S * fps)))
    arad = np.array([r for _, r in _ARM_SAMPLES])
    lrad = np.array([r for _, r in _LEG_SAMPLES])
    orig = jt.copy()                                         # obstacles: everyone's pose before this pass
    for pid, H in Hs.items():
        P = jt[:, pid]
        near = {q: np.linalg.norm(pel[:, q] - pel[:, pid], axis=-1) < NEAR_M for q in Hs if q != pid}
        near = {q: m for q, m in near.items() if m.any()}

        def arm_obstacles(pts, rad, with_ball, idx=None, include_self=True):
            """depth [N, K] and push [N, K, 3] of points out of: others' trunks/heads, the ball, and optionally own body."""
            n = len(pts)
            sl = slice(None) if idx is None else idx
            dep, push = np.full(pts.shape[:2], -1.0), np.zeros(pts.shape)
            def take(d, v):
                nonlocal dep, push
                better = d > dep
                dep, push = np.where(better, d, dep), np.where(better[..., None], v, push)
            spheres = (*(((orig[sl, pid, J["head"]], HEAD_R * H, np.ones(n, bool)),) if include_self else ()),
                       *((orig[sl, q, J["head"]], HEAD_R * Hs[q], m[sl]) for q, m in near.items()),
                       *(((ball[sl], RB, with_ball[sl]),) if with_ball is not None else ()))
            for c, r, use in spheres:
                d = np.where(use[:, None], _sphere_depth(pts, rad, c, r), -1.0)
                u = pts - c[:, None]
                take(d, u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-9) * np.maximum(d, 0)[..., None])
            for q, m in near.items():
                d = np.where(m[sl, None], torso_depth(orig[sl, q], pts, rad / Hs[q], Hs[q]), -1.0)
                take(d, torso_push(orig[sl, q], pts, rad / Hs[q], Hs[q]))
            if include_self:
                lr_p = B_p[sl, 0]
                for s2 in "lr":                                  # own thighs
                    td, tv = _capsule_depth(pts, rad, orig[sl, pid, J[f"{s2}_hip"]], orig[sl, pid, J[f"{s2}_knee"]], (THIGH_PROFILE, H), push=True)
                    # Push out of a thigh laterally outward (never inward across the pelvis/groin into the belly)
                    out_s = lr_p if s2 == "l" else -lr_p
                    inw = np.sum(tv * out_s[:, None], axis=-1)
                    tv = np.where((inw < 0)[..., None], tv - 2.0 * inw[..., None] * out_s[:, None], tv)
                    take(td, tv)
                # own trunk too, so a push out of a thigh does not land the hand in the belly
                take(torso_depth(orig[sl, pid], pts, rad / H, H), torso_push(orig[sl, pid], pts, rad / H, H))
            return dep, push

        B_p = _torso_basis(P)
        for side in ("l", "r") * 2:                      # twice: one obstacle's push can land in another
            sh, el, wr, hd = (P[:, J[f"{side}_{k}"]] for k in ("shoulder", "elbow", "wrist", "hand"))
            on_ball = (holder == pid) & (np.linalg.norm(hd - ball, axis=-1) < 0.25)
            # free hand (and wrist) out
            pts = np.stack([wr, hd], 1)
            dep, push = arm_obstacles(pts, np.array([0.016, 0.012]) * H, ~on_ball)
            k = dep.argmax(-1)
            need = push[np.arange(T), k] * (dep.max(-1) > tol)[:, None]
            bad = (dep.max(-1) > tol) & ~on_ball
            if bad.any():
                B = _torso_basis(P)
                d = np.einsum("tji,tj->ti", B, _ramped(np.einsum("tij,tj->ti", B, need) * bad[:, None], bad, seg, ramp))
                d[on_ball] = 0.0
                _move_hand(P, side, d, np.flatnonzero(np.linalg.norm(d, axis=-1) > 1e-5))
            # Even when on_ball during a dribble, the wrist must stay outside the ball surface (palm stays on the ball)
            wr_p, hd_p = P[:, J[f"{side}_wrist"]], P[:, J[f"{side}_hand"]]
            wr_d = _sphere_depth(wr_p[:, None], np.array([0.016 * H]), ball, RB)[:, 0]
            wbad = is_drib & on_ball & (wr_d > tol)
            if wbad.any():
                u = wr_p - ball
                u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-9)
                wneed = u * np.maximum(wr_d + 0.004, 0.0)[:, None]
                B = _torso_basis(P)
                wd = np.einsum("tji,tj->ti", B, _ramped(np.einsum("tij,tj->ti", B, wneed) * wbad[:, None], wbad, seg, ramp))
                wd[~is_drib] = 0.0
                widx = np.flatnonzero(np.linalg.norm(wd, axis=-1) > 1e-5)
                if len(widx):
                    hd_old = hd_p[widx].copy()
                    hlen = np.linalg.norm(hd_old - wr_p[widx], axis=-1, keepdims=True)
                    _move_hand(P, side, wd, widx)
                    wn = P[widx, J[f"{side}_wrist"]]
                    hdir = hd_old - wn
                    P[widx, J[f"{side}_hand"]] = wn + hdir / np.maximum(np.linalg.norm(hdir, axis=-1, keepdims=True), 1e-9) * hlen
            # mid-arm: elbow turn
            sh, el, wr = (P[:, J[f"{side}_{k}"]] for k in ("shoulder", "elbow", "wrist"))
            mid_ball = np.ones(T, bool)                          # the forearm never goes through the ball
            depth_fn = lambda e: arm_obstacles(_arm_points(sh, e, wr), arad * H, mid_ball)[0].max(-1)
            depth0 = depth_fn(el)
            ua, fa = el - sh, wr - el
            flex = np.arccos(np.clip(np.sum(ua * fa, -1) / np.maximum(np.linalg.norm(ua, axis=-1) * np.linalg.norm(fa, axis=-1), 1e-9), -1, 1))
            bad = (depth0 > tol) & (flex > np.radians(22)) & (flex < np.radians(130))
            P[:, J[f"{side}_elbow"]] = _hinge_turn(sh, el, wr, depth_fn, depth0, bad, seg, rate, tol,
                                                   angles=np.radians(np.arange(5, 76, 5)))  # >75 deg flips the elbow upside down
            # last resort for a free arm still penetrating another player's trunk/head or the ball (never own thighs),
            # choosing among push / up / outward / forward-back so it never swings into its own trunk
            sh, el, wr, hd = (P[:, J[f"{side}_{k}"]] for k in ("shoulder", "elbow", "wrist", "hand"))
            free = ~((holder == pid) & (np.linalg.norm(hd - ball, axis=-1) < 0.25))
            dep_ext, push_ext = arm_obstacles(_arm_points(sh, el, wr), arad * H, mid_ball, include_self=False)
            out_dir = B_p[:, 0] if side == "l" else -B_p[:, 0]
            own_fn = lambda idx, s_, e_, w_: torso_depth(P[idx], _arm_points(s_, e_, w_), arad, H).max(-1)
            _swing_arm_generic(P, side, dep_ext, push_ext,
                               lambda idx, s_, e_, w_: arm_obstacles(_arm_points(s_, e_, w_), arad * H, mid_ball, idx=idx, include_self=False)[0].max(-1),
                               free, seg, 0.5 * rate, tol,
                               cand_dirs=(out_dir, B_p[:, 1], -B_p[:, 1], B_p[:, 2]), own_depth_fn=own_fn,
                               bad_tol=0.018, up_vec=B_p[:, 2])
            # Re-clear own torso if _move_hand above pushed a free arm back across the chest
            _swing_arm(P, side, H, own_fn, free, seg, 0.5 * rate, tol, max_angle=np.radians(55.0))

        for side, other in (("l", "r"), ("r", "l")):
            hip, kn, an = (P[:, J[f"{side}_{k}"]] for k in ("hip", "knee", "ankle"))
            oh, ok_, oa = (orig[:, pid, J[f"{other}_{k}"]] for k in ("hip", "knee", "ankle"))

            def leg_depth(e):
                pts = _leg_points(hip, e, an)
                rad = lrad * H
                d = np.maximum(_capsule_depth(pts, rad, oh, ok_, (THIGH_PROFILE, H)), _capsule_depth(pts, rad, ok_, oa, (CALF_PROFILE, H)))
                d = np.maximum(d, _sphere_depth(pts, rad, ball, RB))
                for q, m in near.items():
                    Q = orig[:, q]
                    dq = torso_depth(Q, pts, rad / Hs[q], Hs[q])
                    for s2 in "lr":
                        dq = np.maximum(dq, _capsule_depth(pts, rad, Q[:, J[f"{s2}_hip"]], Q[:, J[f"{s2}_knee"]], (THIGH_PROFILE, Hs[q])))
                        dq = np.maximum(dq, _capsule_depth(pts, rad, Q[:, J[f"{s2}_knee"]], Q[:, J[f"{s2}_ankle"]], (CALF_PROFILE, Hs[q])))
                    d = np.maximum(d, np.where(m[:, None], dq, -1.0))
                return d.max(-1)
            depth0 = leg_depth(kn)
            th, sn = kn - hip, an - kn
            flex = np.arccos(np.clip(np.sum(th * sn, -1) / np.maximum(np.linalg.norm(th, axis=-1) * np.linalg.norm(sn, axis=-1), 1e-9), -1, 1))
            bad = (depth0 > tol) & (flex > np.radians(15))
            P[:, J[f"{side}_knee"]] = _hinge_turn(hip, kn, an, leg_depth, depth0, bad, seg, rate, tol,
                                                   angles=np.radians(np.arange(5, 31, 5)))   # a wider splay looks worse
    for i, frame in enumerate(frames):
        frame["joints"] = jt[i].astype(frame["joints"].dtype)



def _body_push(P, H, pts, rad):
    """Push [T, K, 3] taking points (radius rad, m) out of their owner's trunk, thighs and calves (the deepest)."""
    dep = torso_depth(P, pts, rad / H, H)
    push = torso_push(P, pts, rad / H, H)
    for s2 in "lr":
        for a, b, prof in ((f"{s2}_hip", f"{s2}_knee", THIGH_PROFILE), (f"{s2}_knee", f"{s2}_ankle", CALF_PROFILE)):
            d, v = _capsule_depth(pts, rad, P[:, J[a]], P[:, J[b]], (prof, H), push=True)
            better = d > dep
            dep, push = np.where(better, d, dep), np.where(better[..., None], v, push)
    return dep, push


DRIBBLE_STEER_MAX = 0.28   # m: largest horizontal offset steer_dribble gives the ball at a knot (with the 0.24 m hand
                           # offset the ball stays within ~0.52 m of the pelvis, a normal dribbling width)
DRIBBLE_OUT = 0.10         # m: steer_dribble's starting outward offset at each top
DRIBBLE_STEER_SPEED = 1.8  # m/s: fastest the steering offset may change
DRIBBLE_HELD_FADE_S = 0.25 # s: an offset kept into a pickup (or out of a hold) fades over this many held frames


def steer_dribble(frames, people, fps, ball_radius=0.1194, tol=0.006, iters=8):
    """The dribbled ball around its dribbler's legs and trunk (it passed through the hip and the leading thigh on a
    third of dribble frames). A horizontal offset, linear in time between successive tops of the bounce, so every
    flight stays exactly ballistic and the heights are untouched (knots at the tops and the floor bounces); zero at an
    end that must stay continuous with a flight or another player; the dribbling hand moves with the ball near the
    top. Exported frames only."""
    if not frames:
        return
    T = len(frames)
    jt = np.stack([f["joints"] for f in frames]).astype(float)
    ball = np.stack([np.asarray(f.get("ball_pos", (0.0, 0.0, -9.0)), float) for f in frames])
    ball0 = ball.copy()
    state = [f.get("ball_state") for f in frames]
    holder = np.array([f.get("ball_holder", -1) for f in frames])
    phase = [f.get("dribble_phase") for f in frames]
    cut = [bool(f.get("cut")) for f in frames]
    Hs = {p.pid: float(p.body.height) for p in people if p.pid < jt.shape[1]}
    t = 0
    while t < T:
        if state[t] != "dribble" or holder[t] not in Hs:
            t += 1
            continue
        e = t
        while e + 1 < T and state[e + 1] == "dribble" and holder[e + 1] == holder[t] and not cut[e + 1]:
            e += 1
        run, pid = np.arange(t, e + 1), int(holder[t])
        t = e + 1
        if len(run) < 4:
            continue
        # a run that starts from / ends in the same player holding the ball may keep its offset at that end: the
        # held frames have no flight to keep, and the offset fades over them (the held-ball push takes over)
        # (a run cut by the clip's first / last frame has nothing to stay continuous with there)
        held_start = run[0] > 0 and state[run[0] - 1] == "held" and holder[run[0] - 1] == pid and not cut[run[0]]
        open_start = run[0] == 0 or (held_start and not (run[0] >= 2 and state[run[0] - 2] == "flight"))
        held_end = run[-1] + 1 < T and state[run[-1] + 1] == "held" and holder[run[-1] + 1] == pid and not cut[run[-1] + 1]
        open_end = (run[-1] == T - 1 or held_end
                    or (state[run[-1] + 1] == "flight" and not cut[run[-1] + 1]
                        and any(a == "steal_reach" for a in frames[run[-1]].get("action", ()))))
        H, P = Hs[pid], jt[run, pid]
        z = ball[run, 2]
        # knots at the tops of the bounce and at the actual floor bounces (z local min; horizontal drag on falling
        # impact segments is clamped in _clamp_ko so floor-impact speed stays faithful to the player's run)
        knots = [0] + [i for i in range(1, len(run)) if phase[run[i]] is not None and phase[run[i - 1]] is not None
                       and phase[run[i]] < phase[run[i - 1]]] + [len(run) - 1]
        knots += [i for i in range(1, len(run) - 1) if z[i] <= z[i - 1] and z[i] < z[i + 1] and z[i] < ball_radius + 0.22]
        knots = sorted(set(knots))
        if len(knots) < (2 if (open_start or open_end) else 3):
            continue
        ko = np.zeros((len(knots), 3))
        idx = np.arange(len(run))
        dt = np.diff(knots) / fps
        # start every top of the bounce DRIBBLE_OUT further out to its side (the engine's 0.24 m hand offset puts the
        # ball into the rendered same-side thigh, ~0.22 m out from the pelvis at that height)
        for k, i in enumerate(knots):
            if k == 0 and not (open_start and len(knots) == 2):
                continue
            if k == len(knots) - 1 and not (open_end and run[-1] == T - 1):
                continue
            yaw = float(frames[run[i]]["yaw"][pid])
            left = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
            ko[k] = left * np.sign((ball[run[i]] - P[i, J["pelvis"]]) @ left or 1.0) * DRIBBLE_OUT
        pel_p = P[:, J["pelvis"], :2]
        near_d = {q: np.linalg.norm(jt[run, q, J["pelvis"], :2] - pel_p, axis=-1) < 1.3 for q in Hs if q != pid}
        near_d = {q: m for q, m in near_d.items() if m.any()}
        # Exact backward-drag budget on knot segments containing a floor impact: ||v_raw + v_off|| >= 0.78 * v_player
        imp_lim = np.full(len(knots) - 1, -np.inf)
        imp_dir = np.zeros((len(knots) - 1, 2))
        for k in range(1, len(knots)):
            for i in range(knots[k - 1] + 1, knots[k] + 1):
                if (phase[run[i - 1]] is not None and phase[run[i]] is not None
                        and phase[run[i - 1]] < 0.425 <= phase[run[i]]):
                    vp = float(np.linalg.norm(pel_p[i] - pel_p[i - 1])) * fps
                    vr = (ball[run[i], :2] - ball[run[i - 1], :2]) * fps
                    vrn = float(np.linalg.norm(vr))
                    if vp > 0.5 and vrn > 1e-4:
                        lim = -max(0.0, vrn - 0.78 * vp) * dt[k - 1]
                        if lim > imp_lim[k - 1]:
                            imp_lim[k - 1] = lim
                            imp_dir[k - 1] = vr / vrn

        def _clamp_ko(ko_, def_k_=None):
            for k in range(1, len(knots)):
                if k == len(knots) - 1 and not open_end:
                    continue
                d = ko_[k] - ko_[k - 1]
                spd = (2.6 if (def_k_ is not None and not np.isfinite(imp_lim[k - 1])
                               and (def_k_[k - 1] or def_k_[k])) else DRIBBLE_STEER_SPEED)
                d = d * min(1.0, spd * dt[k - 1] / max(np.linalg.norm(d), 1e-9))
                if np.isfinite(imp_lim[k - 1]):
                    along = float(d[:2] @ imp_dir[k - 1])
                    if along < imp_lim[k - 1]:
                        d = d.copy()
                        d[:2] += (imp_lim[k - 1] - along) * imp_dir[k - 1]
                ko_[k] = ko_[k - 1] + d
            for k in range(len(knots) - 2, -1, -1):
                if k == 0 and not open_start:
                    continue
                d = ko_[k] - ko_[k + 1]
                spd = (2.6 if (def_k_ is not None and not np.isfinite(imp_lim[k])
                               and (def_k_[k] or def_k_[k + 1])) else DRIBBLE_STEER_SPEED)
                d = d * min(1.0, spd * dt[k] / max(np.linalg.norm(d), 1e-9))
                if np.isfinite(imp_lim[k]):
                    along = float((-d[:2]) @ imp_dir[k])
                    if along < imp_lim[k]:
                        d = d.copy()
                        d[:2] -= (imp_lim[k] - along) * imp_dir[k]
                ko_[k] = ko_[k + 1] + d
            return ko_

        def_k = np.zeros(len(knots), bool)

        for _ in range(iters):
            off = np.stack([np.interp(idx, knots, ko[:, k]) for k in range(3)], 1)
            b_run = (ball[run] + off)[:, None]
            dep, push = _body_push(P, H, b_run, np.array([ball_radius]))
            dep, push = dep[:, 0], push[:, 0]
            push[:, 2] = 0.0
            def_hit = np.zeros(len(run), bool)
            for q, m in near_d.items():
                dq, vq = _body_push(jt[run, q], Hs[q], b_run, np.array([ball_radius]))
                dq, vq = np.where(m, dq[:, 0], 0.0), vq[:, 0]
                vq[:, 2] = 0.0
                # Also repel from the gap between a defender's legs below hip height so dribbles don't nutmeg them
                dxy_q = b_run[:, 0, :2] - jt[run, q, J["pelvis"], :2]
                dn_q = np.linalg.norm(dxy_q, axis=-1)
                c_dep = np.where(m & (b_run[:, 0, 2] < 0.50 * Hs[q]), (0.20 + ball_radius) - dn_q, 0.0)
                use_c = c_dep > dq
                if use_c.any():
                    cv = np.zeros_like(vq)
                    cv[:, :2] = dxy_q / np.maximum(dn_q, 1e-6)[:, None] * np.maximum(c_dep, 0.0)[:, None]
                    dq = np.where(use_c, c_dep, dq)
                    vq = np.where(use_c[:, None], cv, vq)
                hit = dq > tol
                if not hit.any():
                    continue
                def_hit |= hit
                # When a defender crowds the dribbler (sn < 1.15 m), pushing straight back toward the dribbler
                # pinches the ball into the dribbler's own thighs. Redirect inward push laterally to the hip side.
                sep = jt[run, q, J["pelvis"], :2] - pel_p
                sn = np.linalg.norm(sep, axis=-1, keepdims=True)
                u_sep = sep / np.maximum(sn, 1e-6)
                perp2 = np.stack([-u_sep[:, 1], u_sep[:, 0]], -1)
                lat_b = np.sum((b_run[:, 0, :2] - pel_p) * perp2, -1)
                hand_lat = np.where(
                    np.linalg.norm(P[:, J["l_hand"]] - ball[run], axis=-1)
                    < np.linalg.norm(P[:, J["r_hand"]] - ball[run], axis=-1),
                    np.sum((P[:, J["l_shoulder"], :2] - pel_p) * perp2, -1),
                    np.sum((P[:, J["r_shoulder"], :2] - pel_p) * perp2, -1),
                )
                bsgn = np.where(np.abs(lat_b) > 0.03, np.sign(lat_b), np.where(hand_lat >= 0, 1.0, -1.0))
                inward = np.maximum(0.0, np.sum(vq[:, :2] * (-u_sep), -1))
                crowd = hit & (sn[:, 0] < 1.15) & (inward > 0.25 * dq)
                vq_adj = vq.copy()
                vq_adj[:, :2] = np.where(
                    crowd[:, None],
                    vq[:, :2] + inward[:, None] * (perp2 * bsgn[:, None]),
                    vq[:, :2],
                )
                push = np.where(hit[:, None], push + vq_adj, push)
                dep = np.maximum(dep, dq)
            hz = np.linalg.norm(push, axis=-1)
            need = np.where((dep > tol)[:, None], push / np.maximum(hz, 1e-9)[:, None] * (dep / np.maximum(hz / np.maximum(dep, 1e-9), 0.3))[:, None], 0.0)
            if not (dep > tol).any():
                break
            add = np.zeros_like(ko)
            best = np.zeros(len(knots))
            def_k = np.zeros(len(knots), bool)
            for i in np.flatnonzero(dep > tol):
                k = int(np.searchsorted(knots, i, side="right")) - 1
                k = min(k, len(knots) - 2)
                u = (i - knots[k]) / max(knots[k + 1] - knots[k], 1)
                for kk, w in ((k, 1 - u), (k + 1, u)):
                    # Never bleed a defender-avoidance offset into an adjacent held gather/catch
                    if def_hit[i] and ((kk == 0 and held_start) or (kk == len(knots) - 1 and held_end)):
                        continue
                    if def_hit[i]:
                        def_k[kk] = True
                    m = np.linalg.norm(need[i]) * w
                    if m > best[kk]:
                        best[kk], add[kk] = m, need[i] / max(w, 0.5)
            if not open_start:
                add[0] = 0.0
            if not open_end:
                add[-1] = 0.0
            ko = ko + 0.8 * add
            n = np.linalg.norm(ko, axis=-1, keepdims=True)
            spin_k = np.array([frames[run[i]]["action"][pid] == "spin_move" for i in knots])[:, None]
            lim_k = np.where(def_k[:, None], 0.40, np.where(spin_k, 0.34, DRIBBLE_STEER_MAX))
            ko = ko * np.minimum(1.0, lim_k / np.maximum(n, 1e-9))   # past that a nudge reads as a yank
            ko = _clamp_ko(ko, def_k)
        # the offset moves at most DRIBBLE_STEER_SPEED against the body (and never drags backward behind a running
        # dribbler, keeping floor-bounce horizontal speed faithful to the player's run)
        ko = _clamp_ko(ko, def_k)
        off = np.stack([np.interp(idx, knots, ko[:, k]) for k in range(3)], 1)
        if np.abs(off).max() < 1e-4:
            continue
        # fade an open end's offset over the neighbouring held frames
        fade = max(2, int(round(DRIBBLE_HELD_FADE_S * fps)))
        ext, ext_off = [], []
        for end, step, o in ((open_start, -1, off[0]), (open_end, 1, off[-1])):
            if not end or np.linalg.norm(o) < 1e-4:
                continue
            i0 = run[0] if step < 0 else run[-1]
            for k in range(1, fade + 1):
                i = i0 + step * k
                if not (0 <= i < T and state[i] == "held" and holder[i] == pid) or cut[i if step > 0 else i + 1]:
                    break
                # Never shift a 1-frame catch-from-flight backward (would spike the catch hand step)
                if step < 0 and i > 0 and state[i - 1] == "flight":
                    break
                u = 1 - k / (fade + 1)
                eo = o * u * u * (3 - 2 * u)
                # Never push a held ball farther than the holding hand's arm can reach (arm_ik would clamp the
                # wrist short while ball[i] kept moving, detaching the hand from the ball).
                for sd in ("l", "r"):
                    sh, el, wr, hd = (jt[i, pid, J[f"{sd}_{n}"]] for n in ("shoulder", "elbow", "wrist", "hand"))
                    if np.linalg.norm(hd - ball[i]) < 0.25:
                        reach = 0.985 * (np.linalg.norm(el - sh) + np.linalg.norm(wr - el))
                        if np.linalg.norm(wr + eo - sh) > reach:
                            # Binary-search largest fraction of eo that stays within arm reach.
                            lo_, hi_ = 0.0, 1.0
                            for _ in range(10):
                                mid = 0.5 * (lo_ + hi_)
                                if np.linalg.norm(wr + eo * mid - sh) <= reach:
                                    lo_ = mid
                                else:
                                    hi_ = mid
                            eo = eo * lo_
                ext.append(i); ext_off.append(eo)
        if ext:
            run = np.concatenate([run, ext])
            off = np.concatenate([off, ext_off])
            order = np.argsort(run)
            run, off = run[order], off[order]
            P = jt[run, pid]
        for side in ("l", "r"):
            u = np.clip((0.40 - np.linalg.norm(P[:, J[f"{side}_hand"]] - ball[run], axis=-1)) / 0.15, 0, 1)
            w = u * u * (3.0 - 2.0 * u)
            # eased in time as well: the rising ball reaches the hand within a frame, and the hand took the whole
            # offset in that frame
            for i in range(1, len(w)):
                w[i] = max(w[i], w[i - 1] - 0.25)
            for i in range(len(w) - 2, -1, -1):
                w[i] = max(w[i], w[i + 1] - 0.25)
            follow = w[:, None]
            Q = jt[:, pid]
            d = np.zeros((T, 3))
            d[run] = off * follow
            _move_hand(Q, side, d, run[follow[:, 0] > 1e-3])
        ball[run] += off
    for i, frame in enumerate(frames):
        frame["joints"] = jt[i].astype(frame["joints"].dtype)
        if "ball_pos" in frame:
            frame["ball_pos"] = ball[i].astype(np.asarray(frame["ball_pos"]).dtype)
    _sync_ball_vel(frames, ball0, ball, fps)


WRIST_MAX_BEND = np.radians(85.0)     # hand vs forearm: wrist flexion / extension range (extension holding a ball overhead ~85)


def steady_wrists(frames):
    """Keep the hand inside the wrist's range: the wrist->hand segment may bend at most WRIST_MAX_BEND off the
    forearm line (it reached 90-160 deg holding, catching and dribbling). Vectorised over all frames; only the
    hand point moves, along the arc toward the forearm line, so its length is unchanged."""
    if not frames:
        return
    jt = np.stack([f["joints"] for f in frames]).astype(float)
    for side in ("l", "r"):
        el, wr, hd = (jt[:, :, J[f"{side}_{n}"]] for n in ("elbow", "wrist", "hand"))
        f = wr - el
        f /= np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-9)
        h = hd - wr
        L = np.linalg.norm(h, axis=-1, keepdims=True)
        hu = h / np.maximum(L, 1e-9)
        cos = np.clip(np.sum(f * hu, -1), -1, 1)
        over = (np.arccos(cos) > WRIST_MAX_BEND) & (L[..., 0] > 1e-6)
        if not over.any():
            continue
        side_dir = hu - f * cos[..., None]
        sn = np.linalg.norm(side_dir, axis=-1, keepdims=True)
        # a hand folded straight back along the forearm has no bending plane: bend it in the horizontal plane (or
        # about x when the forearm is vertical) so it keeps its length
        alt = np.cross(f, np.array([0.0, 0.0, 1.0]))
        alt = np.where(np.linalg.norm(alt, axis=-1, keepdims=True) > 1e-6, alt, np.cross(f, np.array([1.0, 0.0, 0.0])))
        alt /= np.maximum(np.linalg.norm(alt, axis=-1, keepdims=True), 1e-9)
        side_dir = np.where(sn > 1e-6, side_dir / np.maximum(sn, 1e-9), alt)
        new = wr + (f * np.cos(WRIST_MAX_BEND) + side_dir * np.sin(WRIST_MAX_BEND)) * L
        jt[:, :, J[f"{side}_hand"]] = np.where(over[..., None], new, hd)
    for i, frame in enumerate(frames):
        frame["joints"] = jt[i].astype(frame["joints"].dtype)
