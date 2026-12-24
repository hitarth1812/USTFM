# Verification data

Per-video results and scripts behind the software article. All scores use the released checkpoint; label 1 means fake.
The Mamba layers ran with the pure-PyTorch port in full precision.

| File | Content |
|---|---|
| `official518_rescored.csv` | Scores of the 518 official Celeb-DF v2 test videos with the code in this repository |
| `official518_earlier_code.csv` | Scores of the same videos with the earlier code version, which used RetinaFace as the fallback detector |
| `detector_tiers.csv` | Video, then the number of frames handled by MediaPipe, the Haar cascade and the full-frame fallback, then eye or mouth crops missing in landmark frames |
| `robustness_scores.csv` | Video, label, condition, score, then the number of frames without located eyes and mouth (347 videos, 13 conditions) |
| `robustness_summary.json` | Metrics per condition, computed from `robustness_scores.csv` |
| `timing_gpu.json`, `timing_cpu.json` | Seconds per processing stage on an Intel i7-13650HX laptop with an NVIDIA RTX 3050 6 GB |

| Script | Purpose |
|---|---|
| `full_metrics.py` | Recomputes all metrics with 95% bootstrap intervals |
| `plots.py`, `audit_figure.py` | Redraw the fallback, threshold and audit figures |
| `robustness.py` | Scores the unseen videos after degrading the sampled frames |
| `robustness_analysis.py` | Computes the table and figure of the degradation test |
| `stage_timing.py` | Measures the time per processing stage |
| `extension_points.py` | Builds each model variant listed in the article and runs one forward pass |

```bash
python full_metrics.py <code dir> <Celeb-DF v2 dir>
python plots.py <code dir> <Celeb-DF v2 dir>
python audit_figure.py <code dir> <Celeb-DF v2 dir>
python robustness.py <code dir> <checkpoint> <Celeb-DF v2 dir> <out.csv>
python robustness_analysis.py <code dir> [scores.csv]
python stage_timing.py <code dir> <checkpoint> <Celeb-DF v2 dir> <cuda|cpu> <videos> <out.json>
python extension_points.py <code dir>
```

The figure scripts write to the parent directory. No videos are included.
