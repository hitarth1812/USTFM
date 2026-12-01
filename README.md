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

| Subset | Videos | AUC | Accuracy @ 0.5 |
|---|---|---|---|
| Videos unseen during training/validation | 347 (55 real, 292 fake) | 0.9848 | 93.9% |
| Full official test list | 518 (178 real, 340 fake) | 0.9907 | 94.4% |

The training split was a random split of all Celeb-DF videos, so 171 of the 518 official test videos were used for training or validation; the 347-video row is the fair number.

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
