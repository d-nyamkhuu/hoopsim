"""Group clips by motion similarity and count unique motions at increasing looseness.

usage: python -I group_clips.py <similarity.json> <out_csv>
"""
import csv, json, re, sys
from collections import Counter, defaultdict

d = json.load(open(sys.argv[1]))
names, lens = d["names"], d["lens"]
N = len(names)


def rel(key, thr, mode):
    """Yield (i, j) pairs where the shorter clip is covered >= thr by the other (mode 'shorter'),
    or both directions >= thr (mode 'both')."""
    m = d[key]
    for i, js in m.items():
        i = int(i)
        for j, (frac, _) in js.items():
            j = int(j)
            if i == j:
                continue
            back = m.get(str(j), {}).get(str(i), [0, 0])[0]
            if mode == "both":
                if frac >= thr and back >= thr and abs(lens[i] - lens[j]) <= max(2, 0.1 * max(lens[i], lens[j])):
                    yield i, j
            else:  # i is the shorter (or equal) clip and is covered by j
                if lens[i] <= lens[j] and frac >= thr:
                    yield i, j


class DSU:
    def __init__(self, n): self.p = list(range(n))
    def f(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def u(self, a, b): self.p[self.f(a)] = self.f(b)
    def groups(self): return len({self.f(i) for i in range(len(self.p))})


levels = [
    ("exact duplicate (same motion, same length, <=1.5 cm)", [("same", 0.95, "both")]),
    ("+ trimmed sub-clip of another clip", [("same", 0.90, "shorter")]),
    ("+ left/right mirror of another clip", [("mir", 0.90, "shorter")]),
    ("+ near-variant (<=5 cm, incl. mirrored)", [("near", 0.80, "shorter"), ("mir_near", 0.80, "shorter")]),
    ("+ shares >=50% of its frames with another clip", [("near", 0.50, "shorter"), ("mir_near", 0.50, "shorter")]),
]
dsu, pairs_at = DSU(N), {}
print(f"{N} clips")
for label, rules in levels:
    new = 0
    for key, thr, mode in rules:
        for i, j in rel(key, thr, mode):
            if dsu.f(i) != dsu.f(j):
                new += 1
            dsu.u(i, j)
    print(f"  {label:58s} -> {dsu.groups():5d} distinct motions")

# final grouping table (loosest level), with name family for context
fam = lambda n: re.sub(r"[A-Z]$|[A-Z][A-Z]?$", "", re.sub(r"^\d+_", "", n)) or "(unnamed)"
roots = defaultdict(list)
for i in range(N):
    roots[dsu.f(i)].append(i)
sizes = Counter(len(v) for v in roots.values())
print("group size distribution (loosest):", dict(sorted(sizes.items())))
big = sorted(roots.values(), key=len, reverse=True)[:12]
for g in big:
    print(f"  {len(g):4d} clips  e.g. {', '.join(names[i] for i in g[:6])}")
with open(sys.argv[2], "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["clip", "frames", "group_id", "group_size"])
    gid = {r: k for k, r in enumerate(sorted(roots, key=lambda r: -len(roots[r])))}
    for i in range(N):
        r = dsu.f(i); w.writerow([names[i], lens[i], gid[r], len(roots[r])])
