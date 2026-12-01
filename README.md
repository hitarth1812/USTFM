# USTFM — Deepfake Video Detection

Gradio demo and evaluation code for **USTFM** (Unified Spatio-Temporal Forgery Mamba), a video deepfake detector.

## How it works

1. **Frame sampling** — 16 frames are sampled uniformly across the video.
2. **Facial regions** — MediaPipe Face Landmarker crops three regions per frame: full face (224×224), periocular / eyes (112×224) and orofacial / mouth (112×112). Missing regions are replaced by a learned occlusion token.
3. **Feature stems** — each region goes through an RGB FasterViT-0 branch and an SRM noise-residual branch (FasterViT-0 on SRM-filtered input); the two 512-d features are concatenated and projected to 512-d.
4. **Sequence** — 16 frames × 3 regions = 48 tokens + positional encoding + a CLS token.
5. **Encoder** — 4 bidirectional Mamba blocks.
6. **Head** — MLP on the CLS token → one logit → `sigmoid` = deepfake probability. Verdict is `FAKE` if probability > threshold.

## Results — Celeb-DF v2 official test list

Checkpoint `best_model.pt` (best validation AUC 0.9846, epoch 10), threshold 0.5.

| Metric | Unseen videos (347) | Full test list (518) |
|---|---|---|
| Videos (real / fake) | 55 / 292 | 178 / 340 |
| **AUC** | **0.9848** | 0.9907 |
| Accuracy | 93.9% | 94.4% |
| Fakes caught (TPR / recall) | 95.5% | 95.6% |
| Real videos flagged as fake (FPR) | 14.5% | 7.9% |
| Precision (FAKE verdicts that are right) | 97.2% | 95.9% |

**Why two columns:** training used a random split of all Celeb-DF videos instead of the official list, so 171 of the 518 official test videos (144 train, 27 validation) were seen during training. The **unseen 347** column is the fair result. Celeb-DF identities also overlap between training and test, so neither column measures generalisation to unseen people.

### Unseen videos (347) — reported result

![Confusion matrix and ROC curve, 347 unseen Celeb-DF v2 test videos](docs/celebdf_unseen347_cm_roc.png)

| Actual \ Predicted | REAL | FAKE |
|---|---|---|
| **REAL (55)** | 47 (85.5%) | 8 (14.5%) |
| **FAKE (292)** | 13 (4.5%) | 279 (95.5%) |

Fake detection is stable at ~95.5%; the weak spot is real videos (14.5% false positives, from only 55 real samples, so ±~2 points per video). The ROC curve suggests a stricter threshold, chosen on validation data, could cut false positives with little loss in recall.

### Full official test list (518) — includes training overlap

![Confusion matrix and ROC curve, full Celeb-DF v2 test list](docs/celebdf_full518_cm_roc.png)

| Actual \ Predicted | REAL | FAKE |
|---|---|---|
| **REAL (178)** | 164 (92.1%) | 14 (7.9%) |
| **FAKE (340)** | 15 (4.4%) | 325 (95.6%) |

## Setup

```bash
pip install -r requirements.txt
```

`mamba-ssm` only builds on Linux with CUDA. Without it, `model_def.py` uses `MambaRef`, a pure-PyTorch port of `mamba_ssm.Mamba` with an identical parameter layout, so checkpoints trained with `mamba-ssm` load unchanged. Set `USTFM_SSM=simple` to use the older simplified SSM for checkpoints trained with it.

### Model weights (not included)

Place the checkpoint (e.g. `best_model.pt`) in this folder or its parent folder. `face_landmarker.task` is downloaded automatically on first run.

## Run the demo

```bash
python app.py
```

Open http://localhost:7860, choose a checkpoint and upload a video.

**Threshold:** if `optimal_threshold_<checkpoint>.json` exists, it is used; otherwise the app calibrates one on first load from `../data/train/metadata.json` (Youden's J). The repo ships `optimal_threshold_best_model.json` = 0.5 for `best_model.pt`.

## Evaluate on Celeb-DF v2

```bash
python scripts/eval_celebdf.py --data /path/to/Celeb-DF-v2 --ckpt best_model.pt --out results.csv
```

Uses `List_of_testing_videos.txt` (label 1 = real) and reports AUC, accuracy at 0.5 and at the Youden-optimal threshold. The CSV is resumable; `--limit 20` runs a quick 10 real + 10 fake check.
