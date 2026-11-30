"""Build the phase-indexed locomotion library from CMU ASF/AMC files.

    python tools/build_mocap_lib.py [raw_dir] [out_dir]        (defaults: raw/  assets_mocap/)

Input: <raw_dir>/<subject>.asf and <raw_dir>/<subject>_<trial>.amc from http://mocap.cs.cmu.edu
(CMU Graphics Lab Motion Capture Database; created with funding from NSF EIA-0196217).
Output: <out_dir>/locomotion.npz (see sim2rim.sim.mocap.Library) and a text report on stdout.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mocap_extract as M  # noqa: E402

G = 9.81
# gait -> (kind, list of (variant_tag, CMU trials)). First variant is the canonical default for gait-level stats.
# kind: fwd / back = symmetric cycles, lat = sideways slide (stored moving left)
GAITS = [
    ("walk", "fwd", [
        ("s16", ["16_15"]),
        ("s08", ["08_02"]),
        ("s35", ["35_01", "35_02"]),
        ("s39", ["39_01"]),
    ]),
    ("jog", "fwd", [
        ("s16", ["16_35", "16_36"]),
        ("s02", ["02_03"]),
        ("s38", ["38_03"]),
        ("s35", ["35_17", "35_18"]),
    ]),
    ("run", "fwd", [
        ("s09", ["09_01", "09_02", "09_03"]),
        ("s35", ["35_19", "35_20"]),
    ]),
    ("sprint", "fwd", [
        ("s16_a", ["16_45", "16_46"]),
        ("s16_b", ["16_55"]),
    ]),
    ("shuffle", "lat", [
        ("s102_fast", ["102_27", "102_28"]),
        ("s102_med", ["102_26"]),
        ("s141", ["141_32"]),
    ]),
    ("backpedal", "back", [
        ("s141", ["141_31"]),
    ]),
]


def strikes(mask):
    """Frames where a stance phase starts / ends: (strike frames, toe-off frames)."""
    d = np.diff(mask.astype(int))
    return list(np.flatnonzero(d == 1) + 1), list(np.flatnonzero(d == -1) + 1)


def cycles_of(c, kind, fps=M.CMU_FPS):
    """Clean cycles of a clip: list of dict(ch [N_CH, N_PHASE] (left strike at phase 0), speed, dur, duty)."""
    con = M.contacts(c)
    ev = {s: strikes(con[s]) for s in "lr"}
    out, swings = [], []
    pv_all = np.linalg.norm(np.gradient(M._smooth_t(c["pelvis"][:, :2], 9), axis=0), axis=-1) * fps
    for s, o in (("l", "r"), ("r", "l")):
        st = ev[s][0]
        for a, b in zip(st[:-1], st[1:]):
            dur = (b - a) / fps
            if not 0.3 < dur < 1.6:
                continue
            o_st = [x for x in ev[o][0] if a < x < b]
            if len(o_st) != 1:
                continue
            ch, yaw0, vel = M.features(c, a, b)
            speed = float(np.linalg.norm(vel))
            hyaw = ch[M.CH["pelvis_rot"]]
            if abs(hyaw[-1] - hyaw[0]) > 0.30:                 # turning
                continue
            pv = pv_all[max(a, 5):min(b + 1, len(pv_all) - 5)]
            lo = 0.45 if kind == "lat" else 0.75
            if pv.min() < lo * speed or pv.max() > (2 - lo) * speed + 0.3:   # accelerating / stopping
                continue
            fwd_v, lat_v = vel[0], vel[1]
            if kind == "fwd" and not (fwd_v > 0.9 * speed):
                continue
            if kind == "back" and not (fwd_v < -0.9 * speed):
                continue
            mirror = s == "r"
            if kind == "lat":
                if abs(lat_v) < 0.8 * speed:
                    continue
                # stored moving left with the lead (left) foot striking at phase 0
                if (lat_v > 0) != (s == "l"):
                    continue
            cyc = M.resample_cycle(ch)
            if mirror:
                cyc = M.mirror_curves(cyc)
            duty = float(con[s][a:b].mean())
            rel = (o_st[0] - a) / (b - a)
            out.append(dict(ch=cyc, speed=speed, dur=dur, duty=duty, other_strike=rel, span=(a, b), foot=s))
            # swing spans of both feet inside this cycle
            for f in "lr":
                offs, ons = ev[f][1], ev[f][0]
                for t0 in offs:
                    nxt = [x for x in ons if x > t0]
                    if not nxt:
                        continue
                    t1 = nxt[0]
                    if t0 < a - 2 or t1 > b + 2 or t1 - t0 < 6:
                        continue
                    swings.append(swing_profile(c, f, t0, t1))
    return out, swings


def swing_profile(c, f, t0, t1):
    """Swing-foot shape between toe-off t0 and strike t1 (ankle): height above the start-end line as a
    fraction of leg length, progress 0..1 along the start-end line, foot pitch (+ = toes down)."""
    p = c[f"{f}_ankle"][t0:t1 + 1]
    n = len(p)
    s = np.linspace(0, 1, n)
    d = p[-1, :2] - p[0, :2]
    L = max(float(np.linalg.norm(d)), 1e-6)
    x = ((p[:, :2] - p[0, :2]) @ d) / (L * L)
    h = (p[:, 2] - (p[0, 2] + (p[-1, 2] - p[0, 2]) * s)) / c["leg_len"]
    ft = c[f"{f}_ball"] - c[f"{f}_ankle"]
    ang = np.arctan2(-ft[:, 2], np.linalg.norm(ft[:, :2], axis=-1))          # below horizontal
    con = M.contacts(c)[f]
    rest = float(np.median(ang[con])) if con.any() else float(np.median(ang))
    pitch = ang[t0:t1 + 1] - rest
    si = np.linspace(0, 1, M.N_SWING)
    return np.stack([np.interp(si, s, h), np.interp(si, s, x), np.interp(si, s, pitch)]), L / c["leg_len"]


def _extract_variant(raw_dir, trials, kind):
    cyc, sws, used = [], [], []
    for tr in trials:
        subj = tr.split("_")[0]
        asf, amc = os.path.join(raw_dir, f"{subj}.asf"), os.path.join(raw_dir, f"{tr}.amc")
        if not (os.path.isfile(asf) and os.path.isfile(amc)):
            print(f"  missing {tr}")
            continue
        c = M.load_clip(asf, amc)
        cy, sw = cycles_of(c, kind)
        for k in cy:
            k["froude"] = k["speed"] / np.sqrt(G * c["leg_len"])
            k["trial"] = tr
        cyc += cy
        sws += sw
        if cy:
            used.append(f"{tr}x{len(cy)}")
    if not cyc:
        return None
    durs = np.array([k["dur"] for k in cyc])
    keep = np.abs(durs - np.median(durs)) < 0.2 * np.median(durs)
    cyc = [k for k, m in zip(cyc, keep) if m]
    ch = np.mean([k["ch"] for k in cyc], axis=0)
    if kind != "lat":
        # left-right symmetric gait: average with the mirrored cycle half a period on
        ch = 0.5 * (ch + M.shift_phase(M.mirror_curves(ch), 0.5))
    ch = M.renorm_dirs(ch)
    sw = np.mean([s[0] for s in sws], axis=0)
    # pin the profile ends: height 0 at both ends, progress exactly 0 -> 1 and monotone
    sw[0] -= sw[0, 0] + (sw[0, -1] - sw[0, 0]) * np.linspace(0, 1, M.N_SWING)
    sw[1] = np.maximum.accumulate(np.clip(sw[1], 0, 1))
    sw[1] = (sw[1] - sw[1, 0]) / max(sw[1, -1] - sw[1, 0], 1e-6)
    return dict(ch=ch, sw=sw, speed=float(np.mean([k["froude"] for k in cyc])),
                raw_speed=float(np.mean([k["speed"] for k in cyc])),
                duty=float(np.mean([k["duty"] for k in cyc])),
                cadence=float(np.mean([2.0 / k["dur"] for k in cyc])),
                n=len(cyc), used=used)


def build(raw_dir, out_dir):
    names, curves, sw_h, sw_x, sw_p, speeds, dutys, cads, sources = [], [], [], [], [], [], [], [], []
    v_gait, v_curves, v_sw_h, v_sw_x, v_sw_p, v_speeds, v_dutys, v_cads, v_sources = [], [], [], [], [], [], [], [], []
    deg, C = np.degrees, M.CH
    for gait, kind, variant_specs in GAITS:
        built = []
        for tag, trials in variant_specs:
            res = _extract_variant(raw_dir, trials, kind)
            if res is not None:
                built.append((tag, res))
        if not built:
            print(f"{gait}: no clean cycle found")
            continue
        gi = len(names)
        _, prim = built[0]
        names.append(gait)
        curves.append(prim["ch"])
        sw_h.append(prim["sw"][0]); sw_x.append(prim["sw"][1]); sw_p.append(prim["sw"][2])
        speeds.append(prim["speed"]); dutys.append(prim["duty"]); cads.append(prim["cadence"])
        sources.append(f"{gait}: CMU " + ", ".join(u for _, r in built for u in r["used"]))
        for tag, r in built:
            ch, sw = r["ch"], r["sw"]
            v_gait.append(gi)
            v_curves.append(ch)
            v_sw_h.append(sw[0]); v_sw_x.append(sw[1]); v_sw_p.append(sw[2])
            v_speeds.append(r["speed"]); v_dutys.append(r["duty"]); v_cads.append(r["cadence"])
            v_sources.append(f"{gait}/{tag}: CMU " + ", ".join(r["used"]))
            print(f"{gait:9s} [{tag:9s}] cycles={r['n']:2d} ({', '.join(r['used'])}) speed {r['raw_speed']:.2f} m/s "
                  f"(Fr {r['speed']:.2f}) cadence {r['cadence']:.2f} duty {r['duty']:.2f}\n"
                  f"                      lean {deg(ch[C['lean']].mean()):+.1f} deg  "
                  f"twist +/-{deg(np.ptp(ch[C['twist']]) / 2):.1f} deg  bob +/-{np.ptp(ch[C['bob']]) / 2 * 100:.1f}%  "
                  f"swing h {sw[0].max() * 100:.1f}% leg")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, M.LIB_FILE)
    np.savez_compressed(path, version=M.LIB_VERSION, names=np.array(names), curves=np.array(curves, np.float32),
                        swing_h=np.array(sw_h, np.float32), swing_x=np.array(sw_x, np.float32),
                        swing_pitch=np.array(sw_p, np.float32), speed=np.array(speeds), duty=np.array(dutys),
                        cadence=np.array(cads), sources=np.array(sources),
                        v_gait=np.array(v_gait, np.int32), v_curves=np.array(v_curves, np.float32),
                        v_swing_h=np.array(v_sw_h, np.float32), v_swing_x=np.array(v_sw_x, np.float32),
                        v_swing_pitch=np.array(v_sw_p, np.float32), v_speed=np.array(v_speeds),
                        v_duty=np.array(v_dutys), v_cadence=np.array(v_cads), v_sources=np.array(v_sources),
                        license=np.array("CMU Graphics Lab Motion Capture Database, mocap.cs.cmu.edu. "
                                         "The database was created with funding from NSF EIA-0196217."))
    print(f"wrote {path} ({os.path.getsize(path)} bytes, {len(names)} gaits, {len(v_gait)} variants)")
    return path


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "raw")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "assets_mocap")
    build(raw, out)
