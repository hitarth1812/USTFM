# USTFM: A Unified Spatio-Temporal Forgery Mamba Network for Deepfake Video Detection

![Paper](https://img.shields.io/badge/paper-under%20submission-lightgrey)
![Python](https://img.shields.io/badge/python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-ee4c2c)
[![License: MIT](https://img.shields.io/badge/code%20license-MIT-green)](LICENSE)

Code for the paper by Hitarth Khatiwala and Rahul Dixit. Paper link: `[TO FILL: paper URL/DOI]`

## Overview

USTFM is a video-level deepfake detector. It returns one probability per video that the video is fake.

1. **Frames.** 16 evenly spaced frames per video.
2. **Regions.** MediaPipe Face Landmarker crops the full face (FF, 224×224), the periocular region (PE, 112×224) and the orofacial region (OF, 112×112). If it finds no face, a Haar-cascade or full-frame crop supplies FF, and a learned token replaces PE and OF.
3. **Two-stream stems.** Each region has its own RGB FasterViT-0 and its own noise-residual FasterViT-0. The residual stream starts with a fixed SRM-style bank of 30 filters (90 output channels), which holds three distinct kernels, each repeated.
4. **Sequence.** 16 frames × 3 regions give 48 interleaved tokens, plus a CLS token in the last position.
5. **Encoder and head.** Four bidirectional Mamba blocks, then a two-layer head on the CLS token.

The model has 202,745,515 parameters (202.7M).

## Results

All numbers are taken from the paper and use a decision threshold of 0.5. Fake is the positive class.

### Celeb-DF v2

| Metric | Random split, 200 videos (100 real / 100 fake) | Official list, `Unseen 347` (55 real / 292 fake) |
|---|---|---|
| ROC-AUC | 0.9930 | 0.9848 (95% CI 0.9727–0.9943) |
| EER | 5.00% | 7.23% |
| TPR at 1% FPR target | 90.00% | 78.42% |
| Accuracy | 94.50% | 93.95% |
| Balanced accuracy | 94.50% | 90.50% |
| Recall (TPR) | 95.00% | 95.55% |
| Specificity (TNR) | 94.00% | 85.45% |
| F1 | 0.9453 | 0.9637 |
| MCC | 0.8900 | 0.7823 |
| Log loss | 0.1177 | 0.1874 |
| ECE | 0.0333 | 0.0488 |

`Unseen 347` is the official 518-video test list without the 171 videos that had been used for training (144) or validation (27). They were excluded after training.

![Confusion matrix and ROC curve on Unseen 347](docs/celebdf_unseen347_cm_roc.png)

On all 518 official videos the ROC-AUC is 0.9907, but this figure is affected by the overlap with training ([plot](docs/celebdf_full518_cm_roc.png)).

### Zero-shot transfer to FaceForensics++ (C23)

The Celeb-DF v2 model was applied without fine-tuning to 100 fake videos per method. All five subsets share the same 100 real videos.

| Subset | ROC-AUC |
|---|---|
| Deepfakes | 0.7207 |
| Face2Face | 0.6633 |
| NeuralTextures | 0.5939 |
| FaceSwap | 0.4951 |
| FaceShifter | 0.4521 |
| **Pooled** (mean of the five subsets) | **0.5850** |

## Limitations

> [!WARNING]
> - **The 200-video split is random and not identity-disjoint.** 167 of its 200 test videos involve a celebrity who also appears in training.
> - **`Unseen 347` is video-disjoint, not identity-disjoint.** Of its 325 videos that carry a celebrity identity, 324 share one with the excluded videos. It was also defined after training and has only 55 real videos.
> - **Transfer to FaceForensics++ is weak.** FaceSwap and FaceShifter are at or below chance, and most fakes in every subset are classified as real.
>
> These results do not measure performance on unseen people or unseen manipulation methods. Do not use the model's output as evidence that a video is real or fake.

## Repository structure

```
├── README.md
├── LICENSE                             MIT license for the code
├── CITATION.cff                        citation metadata
├── requirements.txt                    dependencies
├── requirements-cuda.txt               optional CUDA-only Mamba kernels
├── model_def.py                        architecture, frame sampling, region extraction
├── inference.py                        inference pipeline and single-video command line
├── app.py                              Gradio web demo
├── utils.py                            verdict overlay for the demo
├── optimal_threshold_best_model.json   decision threshold used by the demo (0.5)
├── scripts/
│   ├── eval_celebdf.py                 Celeb-DF v2 evaluation and metrics
│   └── export_weights.py               strips optimizer state from a training checkpoint
├── notebooks/                          training and evaluation notebooks (see its README)
├── docs/                               result figures
└── checkpoints/                        put best_model.pt here (not tracked by git)
```

## Installation

Tested with Python 3.10 on Windows 11 and CUDA 12.1.

```bash
git clone https://github.com/hitarth1812/USTFM.git
cd USTFM
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# NVIDIA GPU: install the CUDA build of PyTorch first. Skip this line for CPU.
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

**Mamba backend.** Nothing else is required: without `mamba-ssm`, the code uses a pure-PyTorch port with the same parameter layout, so the same checkpoint loads. On Linux with CUDA you can install the official kernels instead:

```bash
pip install --no-build-isolation -r requirements-cuda.txt
```

Set `USTFM_SSM=ref` to force the PyTorch port when `mamba-ssm` is installed.

**Checkpoint.** Download `best_model.pt` from `[TO FILL: checkpoint download URL]` and save it as `checkpoints/best_model.pt`. To keep it elsewhere, pass `--ckpt` or set `USTFM_CKPT`.

**Face landmarker.** `face_landmarker.task` is downloaded on first use. For offline machines, set `USTFM_LANDMARKER` to a local copy.

## Dataset preparation

This repository contains no dataset files. Request access from the dataset authors, follow their terms of use, and do not redistribute the videos.

- **Celeb-DF v2:** https://github.com/yuezunli/celeb-deepfakeforensics
- **FaceForensics++:** https://github.com/ondyari/FaceForensics (the paper uses the C23 videos)

Expected layout for Celeb-DF v2:

```
data/Celeb-DF-v2/
├── Celeb-real/
├── Celeb-synthesis/
├── YouTube-real/
└── List_of_testing_videos.txt
```

`unseen347` and `random200` replay the paper's split from the file listing, so they need the complete dataset (890 real and 5,639 fake videos).

## Reproducing the evaluation

**Single video**

```bash
python inference.py --video path/to/video.mp4 --ckpt checkpoints/best_model.pt
```

**Celeb-DF v2**

```bash
# Unseen 347
python scripts/eval_celebdf.py --data data/Celeb-DF-v2 --ckpt checkpoints/best_model.pt --split unseen347

# Full official list (518 videos, includes training overlap)
python scripts/eval_celebdf.py --data data/Celeb-DF-v2 --ckpt checkpoints/best_model.pt --split official518

# 200-video random split
python scripts/eval_celebdf.py --data data/Celeb-DF-v2 --ckpt checkpoints/best_model.pt --split random200

# Quick check on 10 real and 10 fake videos
python scripts/eval_celebdf.py --data data/Celeb-DF-v2 --limit 20 --out results/quick.csv
```

Per-video probabilities are written to `results/celebdf_<split>.csv` with four decimals, and an interrupted run resumes from that file. Use a new `--out` file for each checkpoint. `--metrics-only <csv>` recomputes the metrics without the model. Confidence intervals use 1,000 bootstrap resamples with seed 42.

> [!NOTE]
> **Expect small differences on the official list.** The published official-list scores were produced with an earlier version of this code that used RetinaFace when MediaPipe found no face. The current code uses the Haar and full-frame fallbacks described in the paper, as in training. In a partial check of 35 official-list videos, the 31 videos where MediaPipe found a face in every frame matched the published scores to within 0.004. Of the 4 videos that needed the fallback, 2 differed by more than 0.01, and one real video changed from a wrong verdict to a correct one. The full list has not been rescored with the current code.

The FaceForensics++ evaluation has no script in this repository.

**Web demo**

```bash
python app.py --ckpt checkpoints/best_model.pt
```

Then open http://127.0.0.1:7860.

## Citation

```bibtex
@article{khatiwala_ustfm,
  title   = {{USTFM}: A Unified Spatio-Temporal Forgery Mamba Network for Deepfake Video Detection},
  author  = {Khatiwala, Hitarth and Dixit, Rahul},
  journal = {[TO FILL: journal]},
  year    = {[TO FILL: year]},
  doi     = {[TO FILL: DOI]}
}
```

## License

The code in this repository is released under the [MIT License](LICENSE). The checkpoint was fine-tuned from ImageNet-pretrained [FasterViT](https://github.com/NVlabs/FasterViT) weights, and the `fastervit` package is under the NVIDIA Source Code License-NC, which restricts commercial use. Celeb-DF v2 and FaceForensics++ have their own terms.
