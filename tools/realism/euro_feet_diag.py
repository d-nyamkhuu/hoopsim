import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from sim2rim.core.skeleton import J
for path in sys.argv[2:]:
    d = np.load(path); jt, f0, toff, h = d['joints'], int(d['f0']), int(d['toff']), int(d['h'])
    fc, vel, air = d['fc'], d['vel'], d['air']
    sk, bh, edges = [], [], []
    for k in range(f0 + 1, toff + 1):
        for i, sd in enumerate('lr'):
            if fc[k, i] and fc[k - 1, i]:
                v = min(np.linalg.norm((jt[k, h, J[sd + p]] - jt[k - 1, h, J[sd + p]])[:2]) * 30 for p in ('_toe', '_heel'))
                sk.append(v)
            if fc[k, i] and not fc[k - 1, i]:
                edges.append((k - f0, sd))
        a = jt[k, h, [J['l_ankle'], J['r_ankle']], 2]
        if np.linalg.norm(vel[k]) > 2 and not air[k] and a.min() > 0.16:
            bh.append((k - f0, a.round(2).tolist()))
    sk = np.array(sk)
    print(f"{path.split('/')[-1]}: planted-foot skate (contact-flagged) mean {sk.mean():.3f} m/s, max {sk.max():.2f}, n={len(sk)} | plants at rel-frames {edges} | both_high {bh}")
