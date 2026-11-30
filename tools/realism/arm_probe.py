"""Sim-level arm/hand probe over many ball actions.
For frames where a player holds the ball: palm-centre position on the ball (latitude: + above the ball centre,
- below; azimuth: where around the ball in the body frame), palm gap to the ball surface; and for all frames of those
players: elbow direction (swivel: 0 = elbow down, 90 = out sideways), elbow bend, and elbow flips (swivel jumping > 30 deg in one frame).
usage: python -I arm_probe.py <repo> <out.npz> [event:seed ...]"""
import sys, collections
import numpy as np
repo, outp, jobs = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.path.insert(0, repo)
import os  # noqa: E402
import sim2rim.sim.runner as _runner  # noqa: E402
if os.getenv("PROBE_NO_STEADY") == "1":
    _runner.steady_elbows = lambda *a, **k: None
simulate = _runner.simulate
from sim2rim.core.skeleton import J  # noqa: E402
nrm = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
R_BALL = 0.12
rows = collections.defaultdict(list); arms = collections.defaultdict(list); flips = collections.Counter(); nfr = collections.Counter()
flip_log = []
for job in jobs:
    ev, seed = job.split(":"); seed = int(seed)
    r = simulate(required_event=None if ev == "none" else ev, duration=7, seed=seed, fps=30, max_event_attempts=1)
    fs = r["frames"]; jt = np.stack([f["joints"] for f in fs]).astype(float); ball = np.stack([f["ball_pos"] for f in fs]).astype(float)
    hold = np.array([f["ball_holder"] for f in fs]); act = [f["action"] for f in fs]; cut = np.array([f["cut"] for f in fs])
    P = jt.shape[1]
    for p in range(P):
        up = nrm(jt[:, p, J["neck"]] - jt[:, p, J["pelvis"]]); left = jt[:, p, J["l_shoulder"]] - jt[:, p, J["r_shoulder"]]
        left = nrm(left - up * np.sum(left * up, -1, keepdims=True)); fwd = np.cross(left, up)
        for sd in "lr":
            sh, el, wr, hd = (jt[:, p, J[f"{sd}_{n}"]] for n in ("shoulder", "elbow", "wrist", "hand"))
            ua, fa = el - sh, wr - el
            flex = np.degrees(np.arccos(np.clip(np.sum(nrm(ua) * nrm(fa), -1), -1, 1)))
            ax = nrm(wr - sh); e = nrm(ua - ax * np.sum(ua * ax, -1, keepdims=True)); ref = nrm(-up - ax * np.sum(-up * ax, -1, keepdims=True))
            od = left if sd == "l" else -left
            sw = np.degrees(np.arccos(np.clip(np.sum(ref * e, -1), -1, 1))) * np.where(np.sum(e * od, -1) >= 0, 1, -1)
            raised = np.sum(nrm(wr - sh) * up, -1) > 0.35                        # hand well above the shoulder line
            # elbow turn per frame about the shoulder-wrist line, measured in the chest frame (robust for hanging arms)
            Bc = np.stack([fwd, left, up], 1)                                     # [T,3,3] rows fwd,left,up
            ec = np.einsum("tij,tj->ti", Bc, e)
            pw = np.einsum("tji,tj->ti", Bc[1:], ec[:-1])                         # previous elbow dir, current chest frame
            pw = nrm(pw - ax[1:] * np.sum(pw * ax[1:], -1, keepdims=True))
            fj = np.degrees(np.arccos(np.clip(np.sum(pw * e[1:], -1), -1, 1)))
            for i in range(len(fs)):
                a = act[i][p]; name = a if isinstance(a, str) else str(a)
                arms[name].append((flex[i], sw[i], raised[i]))
                nfr[name] += 1
                if i and not cut[i] and fj[i - 1] > 30 and np.linalg.norm(jt[i, p, 0, :2] - jt[i - 1, p, 0, :2]) < 0.5:
                    flips[name] += 1; flip_log.append((job, p, i, sd, name, round(float(fj[i - 1])), round(float(flex[i]))))
                if hold[i] == p:
                    palm = wr[i] + (hd[i] - wr[i]) * 0.45
                    d = palm - ball[i]; dist = np.linalg.norm(d)
                    if dist > 0.30:
                        continue                                                 # this hand is off the ball
                    lat = np.degrees(np.arcsin(np.clip(d[2] / dist, -1, 1)))
                    az = np.degrees(np.arctan2(d @ (left[i] if sd == "l" else -left[i]), -(d @ fwd[i])))   # 0 = behind, 90 = outer side, 180 = front
                    rows[name].append((lat, az, (dist - R_BALL) * 100, sd == "r"))
    print("done", job, flush=True)
print(f"\nPALM ON BALL (held frames; lat + above centre / - below; az 0 behind, 90 outer side; gap = palm to surface cm)")
print(f"{'action':22s} {'n':>5} {'lat p10/p50/p90':>18} {'%top>35':>8} {'%bot<-35':>8} {'az p50':>7} {'gap p50':>8}")
for k, v in sorted(rows.items(), key=lambda kv: -len(kv[1])):
    v = np.array(v)
    if len(v) < 15: continue
    print(f"{k:22s} {len(v):5d} {np.percentile(v[:,0],10):+5.0f}/{np.percentile(v[:,0],50):+4.0f}/{np.percentile(v[:,0],90):+4.0f}   {np.mean(v[:,0]>35)*100:7.0f}% {np.mean(v[:,0]<-35)*100:7.0f}%  {np.median(v[:,1]):+6.0f} {np.median(v[:,2]):+7.1f}")
print(f"\nELBOWS (all frames of each action; swivel 0 = elbow down, 90 = out sideways; raised = hand above shoulder)")
print(f"{'action':22s} {'frames':>7} {'flex p50':>8} {'swivel p50/p95':>15} {'raised: swivel p50/p95':>23} {'flips':>6}")
for k, v in sorted(arms.items(), key=lambda kv: -len(kv[1])):
    v = np.array(v, float)
    if len(v) < 60: continue
    rz = v[v[:, 2] > 0]
    rs = f"{np.percentile(rz[:,1],50):+5.0f}/{np.percentile(rz[:,1],95):+5.0f} ({len(rz):4d})" if len(rz) > 10 else "-"
    print(f"{k:22s} {len(v):7d} {np.percentile(v[:,0],50):8.0f} {np.percentile(v[:,1],50):+7.0f}/{np.percentile(v[:,1],95):+5.0f} {rs:>23} {flips[k]:6d}")
print("\nflips (job, pid, frame, side, action, deg/frame, elbow bend):", flip_log[:25])
np.savez(outp, **{f"palm_{k}": np.array(v) for k, v in rows.items()}, **{f"arm_{k}": np.array(v, float) for k, v in arms.items()})
