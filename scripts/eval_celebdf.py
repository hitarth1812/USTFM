"""Evaluate a USTFM checkpoint on Celeb-DF v2 (Section 4.2 and Appendix A of the paper).

Splits
    official518  every video in List_of_testing_videos.txt (171 of them were used for
                 training or validation, so this column is leaked)
    unseen347    the official list without those 171 videos (video-disjoint,
                 NOT identity-disjoint)
    random200    the paper's 200-video random test split

Per-video probabilities are stored to four decimals. An interrupted run resumes
from the CSV, so use a new --out file for each checkpoint.

    python scripts/eval_celebdf.py --data /path/to/Celeb-DF-v2 --split unseen347
    python scripts/eval_celebdf.py --metrics-only results/celebdf_official518.csv
"""
import argparse
import csv
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss, cohen_kappa_score,
    confusion_matrix, f1_score, log_loss, matthews_corrcoef, precision_score, roc_auc_score,
    roc_curve,
)

REPO = Path(__file__).resolve().parent.parent
SEED = 42
THRESHOLD = 0.5
TEST_LIST = "List_of_testing_videos.txt"
EXPECTED = {"official518": 518, "unseen347": 347, "random200": 200}


def paper_split(root):
    """Replay the paper's random split: 500 / 100 / 100 videos per class.

    Real videos are shuffled with seed 42 and fake videos with seed 43. The result
    depends on the complete Celeb-DF v2 file listing (890 real, 5,639 fake).
    """
    folders = {0: ("Celeb-real", "YouTube-real"), 1: ("Celeb-synthesis",)}
    parts = {"train": [], "val": [], "test": []}
    for label, names in folders.items():
        videos = [f"{d}/{p}" for d in names
                  for p in sorted(f.name for f in (root / d).glob("*.mp4"))]
        if len(videos) != (890, 5639)[label]:
            print(f"[WARN] {len(videos)} videos found for label {label}, expected "
                  f"{(890, 5639)[label]}; the replayed split will differ from the paper's.")
        random.Random(SEED + label).shuffle(videos)
        parts["train"] += [(v, label) for v in videos[:500]]
        parts["val"] += [(v, label) for v in videos[500:600]]
        parts["test"] += [(v, label) for v in videos[600:700]]
    return parts


def load_items(root, split):
    if split == "random200":
        items = paper_split(root)["test"]
    else:
        items = []
        for line in (root / TEST_LIST).read_text().splitlines():
            if line.strip():
                label, rel = line.split()
                items.append((rel, 1 - int(label)))  # the official list uses 1 = real
        if split == "unseen347":
            parts = paper_split(root)
            used = {v for v, _ in parts["train"] + parts["val"]}
            items = [it for it in items if it[0] not in used]
    if len(items) != EXPECTED[split]:
        print(f"[WARN] {split}: {len(items)} videos, expected {EXPECTED[split]}.")
    return items


def compute_metrics(y, p, n_boot=1000):
    """Metrics as defined in Section 3.6 of the paper (fake = positive class)."""
    pred = (p > THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y, p)
    k = np.argmin(np.abs(fpr - (1 - tpr)))
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum((bins == b).mean() * abs(p[bins == b].mean() - y[bins == b].mean())
              for b in range(10) if (bins == b).any())
    rng, boot = np.random.RandomState(SEED), []
    while len(boot) < n_boot:
        idx = rng.randint(0, len(y), len(y))
        if 0 < y[idx].sum() < len(y):
            boot.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "Videos (real / fake)": f"{(y == 0).sum()} / {(y == 1).sum()}",
        "TP / TN / FP / FN": f"{tp} / {tn} / {fp} / {fn}",
        "ROC-AUC": roc_auc_score(y, p),
        "ROC-AUC 95% CI": f"{lo:.4f}-{hi:.4f}",
        "Average precision": average_precision_score(y, p),
        "EER": (fpr[k] + 1 - tpr[k]) / 2,
        "TPR at 1% FPR target": tpr[np.argmax(fpr >= 0.01)],
        "Accuracy": (pred == y).mean(),
        "Balanced accuracy": balanced_accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall (TPR)": tp / (tp + fn),
        "Specificity (TNR)": tn / (tn + fp),
        "F1": f1_score(y, pred, zero_division=0),
        "MCC": matthews_corrcoef(y, pred),
        "Cohen's kappa": cohen_kappa_score(y, pred),
        "Log loss": log_loss(y, p),
        "Brier score": brier_score_loss(y, p),
        "ECE (10 bins)": ece,
    }


def report(rows):
    ok = [r for r in rows if not math.isnan(float(r["prob"]))]
    if len(ok) < len(rows):
        print(f"[WARN] {len(rows) - len(ok)} videos failed and are excluded from the metrics.")
    y = np.array([int(r["is_fake"]) for r in ok])
    p = np.array([float(r["prob"]) for r in ok])
    if len(set(y.tolist())) < 2:
        sys.exit("Metrics need at least one real and one fake video.")
    print()
    for name, value in compute_metrics(y, p).items():
        print(f"{name:<22} {value if isinstance(value, str) else format(value, '.4f')}")


def read_scores(path):
    with open(path, newline="") as f:
        return {r["video"]: r for r in csv.DictReader(f)}  # a retried video keeps its last row


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("CELEBDF_ROOT"),
                    help=f"Celeb-DF v2 root containing {TEST_LIST} (default: $CELEBDF_ROOT)")
    ap.add_argument("--ckpt", default=os.environ.get("USTFM_CKPT", "checkpoints/best_model.pt"),
                    help="checkpoint path (default: $USTFM_CKPT or checkpoints/best_model.pt)")
    ap.add_argument("--split", choices=sorted(EXPECTED), default="official518")
    ap.add_argument("--out", default=None, help="per-video CSV (default: results/celebdf_<split>.csv)")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: auto)")
    ap.add_argument("--limit", type=int, default=0, help="score only N videos (half real, half fake)")
    ap.add_argument("--metrics-only", metavar="CSV", help="recompute metrics from a saved CSV and exit")
    args = ap.parse_args()

    if args.metrics_only:
        report(list(read_scores(args.metrics_only).values()))
        return
    if not args.data:
        ap.error("--data (or $CELEBDF_ROOT) is required")
    root = Path(args.data)
    if not (root / TEST_LIST).is_file():
        ap.error(f"{TEST_LIST} not found in {root}")
    if not os.path.isfile(args.ckpt):
        ap.error(f"checkpoint not found: {args.ckpt}")

    items = load_items(root, args.split)
    if args.limit:
        half = args.limit // 2
        items = [i for i in items if i[1] == 0][:half] + [i for i in items if i[1] == 1][:half]

    out = Path(args.out or f"results/celebdf_{args.split}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = read_scores(out) if out.exists() else {}
    done = {v: r for v, r in done.items() if not math.isnan(float(r["prob"]))}  # retry failures

    sys.path.insert(0, str(REPO))
    from inference import InferencePipeline
    from model_def import MAMBA_AVAILABLE, SSM_BACKEND

    pipe = InferencePipeline(args.ckpt, device=args.device, threshold=THRESHOLD)
    if pipe.roi_extractor.landmarker is None:
        sys.exit("MediaPipe Face Landmarker is unavailable. Scores from the fallback detectors "
                 "alone are not comparable with the paper; fix the installation and rerun.")
    print(f"[INFO] state-space backend: "
          f"{'mamba-ssm' if MAMBA_AVAILABLE else 'pure PyTorch'} (USTFM_SSM={SSM_BACKEND})")

    new_file = not out.exists() or out.stat().st_size == 0
    start = time.time()
    with open(out, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["video", "is_fake", "prob", "error"])
        for n, (rel, label) in enumerate(items, 1):
            if rel in done:
                continue
            try:
                prob, err = pipe.predict_video(str(root / rel))["deepfake_probability"], ""
            except Exception as e:  # keep scoring; the failure is recorded in the CSV
                prob, err = float("nan"), repr(e)[:200]
            writer.writerow([rel, label, f"{prob:.4f}", err])
            f.flush()
            print(f"[{n}/{len(items)}] {rel} fake={label} p={prob:.4f} {err} "
                  f"({time.time() - start:.0f}s)", flush=True)

    scores = read_scores(out)
    report([scores[rel] for rel, _ in items])


if __name__ == "__main__":
    main()
