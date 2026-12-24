"""Table and figure for the degradation test. Usage: python robustness_analysis.py <code dir> [scores.csv]"""
import sys, csv, json
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, sys.argv[1] + "/scripts")
import numpy as np, eval_celebdf as E
from sklearn.metrics import roc_auc_score
src = sys.argv[2] if len(sys.argv) > 2 else H / "robustness_scores.csv"
d = {}
for v, y, c, p, m in csv.reader(open(src)): d.setdefault(c, {})[v] = (int(y), float(p), int(m))
vs = sorted(d["none"]); y = np.array([d["none"][v][0] for v in vs]); P = {c: np.array([d[c][v][1] for v in vs]) for c in d}
ref = {r["video"]: float(r["prob"]) for r in csv.DictReader(open(H / "official518_rescored.csv", newline=""))}
print("videos", len(vs), "real", (y == 0).sum(), "| max |none - stored|", max(abs(ref[v] - p) for v, p in zip(vs, P["none"])), "flips", sum((ref[v] > .5) != (p > .5) for v, p in zip(vs, P["none"])))
rng = np.random.RandomState(42); idx = [i for i in (rng.randint(0, len(y), len(y)) for _ in range(1100)) if 0 < y[i].sum() < len(y)][:1000]
out = {}
for c in d:
    p = P[c]; m = E.compute_metrics(y, p, n_boot=1); dif = [roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], P["none"][i]) for i in idx]; ci = np.percentile([roc_auc_score(y[i], p[i]) for i in idx], [2.5, 97.5])
    out[c] = dict(auc=m["ROC-AUC"], lo=ci[0], hi=ci[1], dlo=np.percentile(dif, 2.5), dhi=np.percentile(dif, 97.5), spec=m["Specificity (TNR)"], rec=m["Recall (TPR)"], acc=m["Accuracy"], bacc=m["Balanced accuracy"], mcc=m["MCC"], eer=m["EER"], changed=int(((p > .5) != (P["none"] > .5)).sum()), fb=sum(d[c][v][2] > 0 for v in vs), cm=m["TP / TN / FP / FN"])
    print(c.ljust(9), {k: (round(float(x), 4) if not isinstance(x, (str, int)) else x) for k, x in out[c].items()})
json.dump({k: {a: (b if isinstance(b, (str, int)) else float(b)) for a, b in x.items()} for k, x in out.items()}, open(H / "robustness_summary.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix", "font.size": 8.5, "pdf.fonttype": 42, "axes.linewidth": .7})
L = [("none", "No degradation"), None, ("jpeg90", "JPEG quality 90"), ("jpeg75", "JPEG quality 75"), ("jpeg50", "JPEG quality 50"), ("jpeg20", "JPEG quality 20"), None,
     ("noise2", r"Noise, $\sigma=2$"), ("noise5", r"Noise, $\sigma=5$"), ("noise10", r"Noise, $\sigma=10$"), None, ("half", "Half resolution"), ("quarter", "Quarter resolution"), None,
     ("blur1", r"Blur, $\sigma=1$"), ("blur2", r"Blur, $\sigma=2$"), None, ("dark50", "Half brightness")]
B, O = "#2a78d6", "#eb6834"; fig, a = plt.subplots(figsize=(5.4, 3.7)); pos = 0; ticks = []
for it in L:
    if it is None: pos += .45; continue
    c, name = it; s, r = out[c]["spec"] * 100, out[c]["rec"] * 100
    a.plot([s, r], [pos, pos], c="#c4c4c4", lw=1.6, zorder=1); a.plot(s, pos, "o", c=B, ms=6, mec="white", mew=.7, zorder=3, clip_on=False, label="Real videos" if c == "none" else None); a.plot(r, pos, "D", c=O, ms=5.4, mec="white", mew=.7, zorder=3, clip_on=False, label="Fake videos" if c == "none" else None)
    ticks.append((pos, name)); pos += 1
a.set_yticks([t[0] for t in ticks], [t[1] for t in ticks]); a.set_ylim(pos - .4, -.7); a.set_xlim(0, 100); a.set_xlabel("Videos classified correctly (%)"); a.grid(axis="x", lw=.4, c="#e3e3e3"); a.set_axisbelow(True)
a.spines[["top", "right", "left"]].set_visible(False); a.tick_params(length=0); a.tick_params(axis="y", pad=8); a.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, frameon=False, handletextpad=.2, fontsize=8.5)
fig.tight_layout(pad=.4); fig.savefig(H.parent / "robustness.pdf"); fig.savefig(sys.argv[3], dpi=170) if len(sys.argv) > 3 else None
