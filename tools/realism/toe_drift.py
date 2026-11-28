"""Per planted run (sim foot_contact flag), drift of toe and heel xy across the run. usage: toe_drift.py npz..."""
import sys, numpy as np
sys.path.insert(0, '.')
from hoopsim.core.skeleton import J
for p in sys.argv[1:]:
    d = np.load(p); jt, fc, f0, toff, h = d["joints"], d["fc"], int(d["f0"]), int(d["toff"]), int(d["h"])
    out = []
    for i, s in enumerate("lr"):
        k = f0
        while k <= toff:
            if fc[k, i]:
                j = k
                while j + 1 <= toff and fc[j + 1, i]:
                    j += 1
                toe = jt[k:j + 1, h, J[s + "_toe"], :2]; heel = jt[k:j + 1, h, J[s + "_heel"], :2]
                out.append(f"{s}@{(k - f0) / 30:+.2f}({j - k + 1}f) toe {np.linalg.norm(toe[-1] - toe[0]) * 100:.0f}cm heel {np.linalg.norm(heel[-1] - heel[0]) * 100:.0f}cm")
                k = j + 1
            else:
                k += 1
    print(p.split('/')[-1], ' | '.join(out))
