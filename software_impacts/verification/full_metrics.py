"""All metrics with 95% bootstrap intervals from the stored scores. Usage: python full_metrics.py <code dir> <Celeb-DF v2 dir>"""
import sys, csv
from pathlib import Path
sys.path.insert(0, sys.argv[1] + "/scripts"); import numpy as np, eval_celebdf as E
rows = {r["video"]: (int(r["is_fake"]), float(r["prob"])) for r in csv.DictReader(open(Path(__file__).with_name("official518_rescored.csv"), newline=""))}
unseen = {v for v, _ in E.load_items(Path(sys.argv[2]), "unseen347")}
sets = {"official": list(rows), "unseen": [v for v in rows if v in unseen], "seen": [v for v in rows if v not in unseen]}
def arr(vs): a = np.array([rows[v] for v in vs]); return a[:, 0].astype(int), a[:, 1]
for name, vs in sets.items():
    y, p = arr(vs); m = E.compute_metrics(y, p); rng = np.random.RandomState(42); boot = []
    while len(boot) < 1000:
        i = rng.randint(0, len(y), len(y))
        if 0 < y[i].sum() < len(y): boot.append(E.compute_metrics(y[i], p[i], n_boot=1))
    print("==", name)
    for k, v in m.items():
        if isinstance(v, str): print(f"{k:24}{v}")
        else: lo, hi = np.percentile([b[k] for b in boot], [2.5, 97.5]); print(f"{k:24}{v:.4f}  [{lo:.4f}, {hi:.4f}]")
print("== by source, unseen")
for d in ("Celeb-real", "YouTube-real", "Celeb-synthesis"):
    for tag, vs in (("unseen", sets["unseen"]), ("official", sets["official"])):
        y, p = arr([v for v in vs if v.startswith(d + "/")]); print(d, tag, len(y), "correct", int(((p > .5) == y).sum()), "median", np.median(p), "IQR", np.percentile(p, [25, 75]).round(4))
