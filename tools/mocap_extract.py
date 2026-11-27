"""Offline CMU ASF/AMC parser and mocap cycle extraction (used only by tools/build_mocap_*.py)."""
from __future__ import annotations

import math
import numpy as np
from hoopsim.sim.mocap import CH, FWD_GAITS, LIB_FILE, LIB_VERSION, N_CH, N_PHASE, N_SWING, chest_frame, mirror_curves, shift_phase

# ----------------------------------------------------------------------------- ASF / AMC parsing
def _euler(rx, ry, rz):
    """Rotation matrices for CMU 'XYZ' angles in degrees (R = Rz · Ry · Rx); inputs broadcast, [..., 3, 3]."""
    rx, ry, rz = np.broadcast_arrays(np.radians(rx), np.radians(ry), np.radians(rz))
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    R = np.empty(rx.shape + (3, 3))
    R[..., 0, 0] = cz * cy
    R[..., 0, 1] = cz * sy * sx - sz * cx
    R[..., 0, 2] = cz * sy * cx + sz * sx
    R[..., 1, 0] = sz * cy
    R[..., 1, 1] = sz * sy * sx + cz * cx
    R[..., 1, 2] = sz * sy * cx - cz * sx
    R[..., 2, 0] = -sy
    R[..., 2, 1] = cy * sx
    R[..., 2, 2] = cy * cx
    return R


def parse_asf(path):
    """Returns dict(bones={name: dict(direction, length, axis, dof)}, children={parent: [names]}, length_unit)."""
    with open(path, errors="replace") as fh:
        lines = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
    bones, children, unit_len, deg = {}, {}, 1.0, True
    i = 0
    section = None
    cur = None
    while i < len(lines):
        ln = lines[i]
        i += 1
        if ln.startswith(":"):
            section = ln.split()[0][1:]
            continue
        tok = ln.split()
        if section == "units":
            if tok[0] == "length":
                unit_len = float(tok[1])
            if tok[0] == "angle":
                deg = tok[1].lower().startswith("deg")
        elif section == "bonedata":
            if tok[0] == "begin":
                cur = dict(dof=[])
            elif tok[0] == "end":
                bones[cur["name"]] = cur
                cur = None
            elif tok[0] == "name":
                cur["name"] = tok[1]
            elif tok[0] == "direction":
                cur["direction"] = np.array([float(x) for x in tok[1:4]])
            elif tok[0] == "length":
                cur["length"] = float(tok[1])
            elif tok[0] == "axis":
                cur["axis"] = np.array([float(x) for x in tok[1:4]])
            elif tok[0] == "dof":
                cur["dof"] = tok[1:]
        elif section == "hierarchy":
            if tok[0] in ("begin", "end"):
                continue
            children[tok[0]] = tok[1:]
    if not deg:
        raise ValueError("ASF in radians is not supported")
    return dict(bones=bones, children=children, length_unit=unit_len)


def parse_amc(path):
    """Returns {bone: [T, ndof] array}."""
    data = {}
    with open(path, errors="replace") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln or ln[0] in "#:" or ln.isdigit():
                continue
            tok = ln.split()
            data.setdefault(tok[0], []).append([float(x) for x in tok[1:]])
    n = len(data["root"])
    return {k: np.asarray(v) for k, v in data.items() if len(v) == n}


CMU_FPS = 120.0
_TO_M = 0.0254          # ASF lengths are inches / length-unit


def _zup(v):
    """CMU (x, y up, z) -> ours (x = cmu z, y = cmu x, z = cmu y): a cyclic permutation, i.e. a rotation."""
    return np.stack([v[..., 2], v[..., 0], v[..., 1]], -1)


def fk(asf, amc):
    """Forward kinematics. Returns (ends, starts, rots): per bone name [T, 3] end / start positions in
    metres (z up) and [T, 3, 3] global rotations in CMU axes ("root" included)."""
    T = len(amc["root"])
    scale = _TO_M / asf["length_unit"]
    root = amc["root"]
    rots = {"root": _euler(root[:, 3], root[:, 4], root[:, 5])}
    ends = {"root": root[:, :3] * scale}
    starts = {"root": ends["root"]}
    stack = ["root"]
    while stack:
        par = stack.pop()
        for name in asf["children"].get(par, []):
            b = asf["bones"][name]
            ang = np.zeros((T, 3))
            if b["dof"] and name in amc:
                for k, d in enumerate(b["dof"]):
                    ang[:, "xyz".index(d[1])] = amc[name][:, k]
            C = _euler(*b["axis"])
            L = C @ _euler(ang[:, 0], ang[:, 1], ang[:, 2]) @ C.T
            rots[name] = rots[par] @ L
            starts[name] = ends[par]
            ends[name] = ends[par] + (rots[name] @ (b["direction"] * b["length"] * scale))
            stack.append(name)
    return ({k: _zup(v) for k, v in ends.items()}, {k: _zup(v) for k, v in starts.items()}, rots)


def canonical(asf, amc):
    """Map a CMU clip onto canonical joint names. Returns dict name -> [T, 3] (metres, z up) plus
    'head_fwd' [T, 3] (unit facing direction of the head) and 'leg_len', 'stature' scalars."""
    ends, _, rots = fk(asf, amc)
    out = {}
    out["l_hip"], out["r_hip"] = ends["lhipjoint"], ends["rhipjoint"]
    out["pelvis"] = 0.5 * (out["l_hip"] + out["r_hip"])
    out["spine"], out["chest"], out["neck"] = ends["lowerback"], ends["upperback"], ends["thorax"]
    out["head"], out["head_top"] = ends["upperneck"], ends["head"]
    for s, S in (("l", "l"), ("r", "r")):
        out[f"{s}_knee"], out[f"{s}_ankle"] = ends[f"{S}femur"], ends[f"{S}tibia"]
        out[f"{s}_ball"], out[f"{s}_toe"] = ends[f"{S}foot"], ends[f"{S}toes"]
        out[f"{s}_shoulder"], out[f"{s}_elbow"] = ends[f"{S}clavicle"], ends[f"{S}humerus"]
        out[f"{s}_wrist"], out[f"{s}_hand"] = ends[f"{S}radius"], ends[f"{S}hand"]
    out["head_fwd"] = _zup(rots["head"] @ np.array([0.0, 0.0, 1.0]))
    B = asf["bones"]
    sc = _TO_M / asf["length_unit"]
    out["leg_len"] = (B["lfemur"]["length"] + B["ltibia"]["length"]) * sc
    out["thigh"], out["shank"] = B["lfemur"]["length"] * sc, B["ltibia"]["length"] * sc
    return out


def load_clip(asf_path, amc_path):
    return canonical(parse_asf(asf_path), parse_amc(amc_path))


# ----------------------------------------------------------------------------- features
def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


_Z_UP = np.array([0.0, 0.0, 1.0])


def chest_frame(l_sh, r_sh):
    """Arm frame axes (x, y, z) as [..., 3] arrays (see module docstring): the chest's heading, upright."""
    if isinstance(l_sh, np.ndarray) and l_sh.ndim == 1:
        yx = float(l_sh[0] - r_sh[0])
        yy = float(l_sh[1] - r_sh[1])
        n = math.hypot(yx, yy)
        inv = 1.0 / (n if n > 1e-9 else 1e-9)
        yx *= inv
        yy *= inv
        return np.array([yy, -yx, 0.0]), np.array([yx, yy, 0.0]), _Z_UP
    z = np.zeros_like(l_sh)
    z[..., 2] = 1.0
    y = (l_sh - r_sh) * np.array([1.0, 1.0, 0.0])
    y = _unit(y)
    x = np.cross(y, z)
    return x, y, z


def trunk_frame(pelvis, neck, l_sh, r_sh):
    """Frame that tilts with the trunk: z = pelvis -> neck, y = shoulder line made orthogonal, x = y × z."""
    z = _unit(neck - pelvis)
    y = l_sh - r_sh
    y = _unit(y - z * (y * z).sum(-1, keepdims=True))
    return np.cross(y, z), y, z


def _smooth_t(x, k):
    """Moving average over time (axis 0), odd window k, edge-padded."""
    if k <= 1:
        return x
    pad = k // 2
    xp = np.concatenate([np.repeat(x[:1], pad, 0), x, np.repeat(x[-1:], pad, 0)], 0)
    c = np.cumsum(np.concatenate([np.zeros_like(xp[:1]), xp], 0), 0)
    return (c[k:] - c[:-k]) / k


def contacts(c, fps=CMU_FPS):
    """Per-foot boolean stance mask [T] from the clip itself: the foot's slowest point (ankle or toe)
    is slow relative to the body and near the floor."""
    out = {}
    pv = np.linalg.norm(np.gradient(_smooth_t(c["pelvis"][:, :2], 9), axis=0), axis=-1) * fps
    body = max(float(np.median(pv)), 0.6)
    for s in "lr":
        sp = []
        for part in ("ankle", "toe"):
            p = _smooth_t(c[f"{s}_{part}"], 5)
            sp.append(np.linalg.norm(np.gradient(p[:, :2], axis=0), axis=-1) * fps)
        slow = np.minimum(sp[0], sp[1]) < 0.35 * body + 0.15
        tz = c[f"{s}_toe"][:, 2]
        low = tz < np.percentile(tz, 5) + 0.06
        m = slow & low
        # remove blips shorter than 40 ms
        k = int(0.04 * fps)
        for val in (True, False):
            i = 0
            while i < len(m):
                if m[i] == val:
                    j = i
                    while j < len(m) and m[j] == val:
                        j += 1
                    if j - i < k and i > 0 and j < len(m):
                        m[i:j] = not val
                    i = j
                else:
                    i += 1
        out[s] = m
    return out


def features(c, i0, i1, fps=CMU_FPS):
    """Per-frame channels [N_CH, n] of frames i0..i1 (inclusive) of a canonical clip, in the heading
    frame of that span, plus the heading yaw and the mean planar velocity in the heading frame."""
    sl = slice(i0, i1 + 1)
    hip = c["l_hip"][sl] - c["r_hip"][sl]
    hyaw = np.unwrap(np.arctan2(-hip[:, 0], hip[:, 1]))          # facing = hip line rotated -90°
    yaw0 = float(hyaw.mean())
    cy, sy = math.cos(yaw0), math.sin(yaw0)
    Rt = np.array([[cy, sy, 0], [-sy, cy, 0], [0, 0, 1.0]])      # world -> heading frame

    def loc(v):
        return v @ Rt.T

    n = i1 - i0 + 1
    ch = np.zeros((N_CH, n))
    ch[CH["pelvis_rot"]] = hyaw - yaw0
    u = _unit(loc(c["neck"][sl] - c["pelvis"][sl]))
    side = np.arcsin(np.clip(u[:, 1], -1, 1))
    lean = np.arctan2(u[:, 0], u[:, 2])
    ch[CH["side_lean"]], ch[CH["lean"]] = side, lean
    # chest yaw: shoulder line with the trunk tilt removed
    shl = loc(c["l_shoulder"][sl] - c["r_shoulder"][sl])
    cl, sl_, cs, ss = np.cos(lean), np.sin(lean), np.cos(side), np.sin(side)
    # R_lean = Ry(lean) · Rx(-side); apply its transpose
    v1 = np.stack([cl * shl[:, 0] - sl_ * shl[:, 2], shl[:, 1], sl_ * shl[:, 0] + cl * shl[:, 2]], -1)
    v2 = np.stack([v1[:, 0], cs * v1[:, 1] + ss * v1[:, 2], -ss * v1[:, 1] + cs * v1[:, 2]], -1)
    ch[CH["twist"]] = np.arctan2(-v2[:, 0], v2[:, 1])
    pz = c["pelvis"][sl][:, 2]
    ch[CH["bob"]] = (pz - pz.mean()) / c["leg_len"]
    X, Y, Z = chest_frame(c["l_shoulder"][sl], c["r_shoulder"][sl])
    Xt, Yt, Zt = trunk_frame(c["pelvis"][sl], c["neck"][sl], c["l_shoulder"][sl], c["r_shoulder"][sl])

    def in_trunk(v):
        return np.stack([(v * Xt).sum(-1), (v * Yt).sum(-1), (v * Zt).sum(-1)], -1)

    def in_chest(v):
        return np.stack([(v * X).sum(-1), (v * Y).sum(-1), (v * Z).sum(-1)], -1)

    hf = in_trunk(c["head_fwd"][sl])
    ch[CH["head_yaw"]] = np.arctan2(hf[:, 1], hf[:, 0])
    ch[CH["head_pitch"]] = np.arctan2(hf[:, 2], np.hypot(hf[:, 0], hf[:, 1]))
    for s in "lr":
        ua = _unit(in_chest(c[f"{s}_elbow"][sl] - c[f"{s}_shoulder"][sl]))
        fa = _unit(in_chest(c[f"{s}_wrist"][sl] - c[f"{s}_elbow"][sl]))
        ch[CH[f"{s}_ua_x"]:CH[f"{s}_ua_x"] + 3] = ua.T
        ch[CH[f"{s}_fa_x"]:CH[f"{s}_fa_x"] + 3] = fa.T
    vel = loc(c["pelvis"][i1] - c["pelvis"][i0])[:2] * fps / max(i1 - i0, 1)
    return ch, yaw0, vel


def resample_cycle(ch, n=N_PHASE, harmonics=8):
    """Time-normalise a [C, m] cycle (first and last sample one period apart) to n phase samples and make
    it exactly periodic: remove the end-to-end drift, keep the first few Fourier harmonics."""
    m = ch.shape[1]
    x = np.linspace(0.0, 1.0, m)
    ch = ch - (ch[:, -1:] - ch[:, :1]) * (x - 0.5)[None]
    xi = np.arange(n * 4) / (n * 4)
    y = np.stack([np.interp(xi, x, r) for r in ch])
    F = np.fft.rfft(y, axis=1)
    F[:, harmonics + 1:] = 0
    y = np.fft.irfft(F, n * 4, axis=1)
    return y[:, ::4]


def shift_phase(c, d):
    """c(φ) -> c(φ + d) for periodic curves [C, N] (linear interpolation)."""
    n = c.shape[-1]
    x = (np.arange(n) + d * n) % n
    i0 = np.floor(x).astype(int) % n
    f = x - np.floor(x)
    return c[..., i0] * (1 - f) + c[..., (i0 + 1) % n] * f


def renorm_dirs(c):
    """Re-normalise the four arm direction blocks of a [N_CH, ...] array."""
    c = c.copy()
    for k in (CH["l_ua_x"], CH["l_fa_x"], CH["r_ua_x"], CH["r_fa_x"]):
        nrm = np.maximum(np.linalg.norm(c[k:k + 3], axis=0, keepdims=True), 1e-9)
        c[k:k + 3] = c[k:k + 3] / nrm
    return c

