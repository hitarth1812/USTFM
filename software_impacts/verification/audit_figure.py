"""Redraw the audit figure: scores of the official test videos, split by use during development.
Usage: python audit_figure.py <code dir> <Celeb-DF v2 dir>"""
import csv, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1] + "/scripts"); import numpy as np, eval_celebdf as E
H = Path(__file__).resolve().parent
new = {r["video"]: (int(r["is_fake"]), float(r["prob"])) for r in csv.DictReader(open(H / "official518_rescored.csv", newline=""))}
sp = E.paper_split(Path(sys.argv[2])); used = {v for v, _ in sp["train"] + sp["val"]}
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42})
g = [("Real,\nunseen", 0, False), ("Real,\nseen", 0, True), ("Fake,\nunseen", 1, False), ("Fake,\nseen", 1, True)]
fig, ax = plt.subplots(figsize=(3.45, 2.35)); r = np.random.RandomState(0)
for i, (l, c, s) in enumerate(g):
    p = np.array([new[v][1] for v in new if new[v][0] == c and (v in used) == s]); err = (p > .5) != bool(c)
    x = i + r.uniform(-.3, .3, len(p)); col = ("#2a78d6", "#eb6834")[c]
    ax.scatter(x[~err], p[~err], s=7, c=col, alpha=.45, lw=0); ax.scatter(x[err], p[err], s=17, facecolors="white", edgecolors=col, marker="D", lw=1, zorder=3)
    ax.text(i, 1.05, f"{err.sum()} of {len(p)} wrong", ha="center", va="bottom", fontsize=7.5, color="#333"); print(l.replace("\n", " "), len(p), err.sum())
ax.axhline(.5, color="#777", lw=.8, ls=(0, (4, 3))); ax.text(1.5, .515, "threshold", ha="center", fontsize=7, color="#555")
ax.set_xticks(range(4), [a[0] for a in g]); ax.set_ylim(-.03, 1.04); ax.set_xlim(-.5, 3.5); ax.set_ylabel("Predicted probability of fake")
ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=2); fig.tight_layout(pad=.3); fig.subplots_adjust(top=.92)
fig.savefig(H.parent / "audit_scores.pdf")
