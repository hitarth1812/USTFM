import os, sys, csv, time
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

import argparse
ap = argparse.ArgumentParser(description="Evaluate a USTFM checkpoint on the Celeb-DF v2 test list.")
ap.add_argument("--data", required=True, help="Celeb-DF v2 root (contains List_of_testing_videos.txt)")
ap.add_argument("--ckpt", required=True, help="path to checkpoint .pt")
ap.add_argument("--out", default="celebdf_results.csv", help="per-video results CSV (resumable)")
ap.add_argument("--limit", type=int, default=0, help="evaluate only N videos (half real, half fake)")
args = ap.parse_args()
DEMO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT, CKPT, OUT, LIMIT = args.data, os.path.abspath(args.ckpt), os.path.abspath(args.out), args.limit

os.chdir(DEMO)
sys.path.insert(0, DEMO)
from inference import InferencePipeline

pipe = InferencePipeline(CKPT)

items = []
for line in open(os.path.join(ROOT, "List_of_testing_videos.txt")):
    lab, rel = line.split()
    items.append((rel, 1 - int(lab)))  # Celeb-DF: 1=real -> fake=0
if LIMIT:
    reals = [i for i in items if i[1] == 0][: LIMIT // 2]
    fakes = [i for i in items if i[1] == 1][: LIMIT // 2]
    items = reals + fakes

done = {}
if os.path.exists(OUT):
    for r in csv.DictReader(open(OUT)):
        done[r["video"]] = r
f = open(OUT, "a", newline="")
w = csv.writer(f)
if not done:
    w.writerow(["video", "is_fake", "prob", "error"])

t0 = time.time()
for n, (rel, y) in enumerate(items, 1):
    if rel in done:
        continue
    try:
        p = float(pipe.predict_video(os.path.join(ROOT, rel))["deepfake_probability"])
        err = ""
    except Exception as e:
        p, err = float("nan"), repr(e)[:200]
    w.writerow([rel, y, p, err]); f.flush()
    print(f"[{n}/{len(items)}] {rel} fake={y} p={p:.4f} {err} ({time.time()-t0:.0f}s)", flush=True)
f.close()

rows = list(csv.DictReader(open(OUT)))
ys = np.array([int(r["is_fake"]) for r in rows]); ps = np.array([float(r["prob"]) for r in rows])
ok = ~np.isnan(ps)
ys, ps = ys[ok], ps[ok]
auc = roc_auc_score(ys, ps)
fpr, tpr, th = roc_curve(ys, ps); j = np.argmax(tpr - fpr)
acc05 = ((ps >= 0.5) == ys).mean(); accj = ((ps >= th[j]) == ys).mean()
print(f"RESULT n={len(ys)} (fake={ys.sum()}, real={(1-ys).sum()}) failed={(~ok).sum()} "
      f"AUC={auc:.4f} acc@0.5={acc05:.4f} best_thr={th[j]:.4f} acc@best={accj:.4f} "
      f"mean_p_real={ps[ys==0].mean():.4f} mean_p_fake={ps[ys==1].mean():.4f}", flush=True)
