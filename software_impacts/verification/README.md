# Verification data

Per-video results behind the software article. All scores use the released checkpoint; label 1 means fake.

| File | Content |
|---|---|
| `official518_rescored.csv` | Scores of the 518 official Celeb-DF v2 test videos with the code in this repository |
| `official518_earlier_code.csv` | Scores of the same videos with the earlier code version, which used RetinaFace as the fallback detector |
| `detector_tiers.csv` | Video, then the number of frames handled by MediaPipe, the Haar cascade and the full-frame fallback, then eye or mouth crops missing in landmark frames |
| `full_metrics.py` | Recomputes all metrics with 95% bootstrap intervals |
| `plots.py` | Redraws the fallback and threshold figures |

```bash
python full_metrics.py <code dir> <Celeb-DF v2 dir>
python plots.py <code dir> <Celeb-DF v2 dir>
```

The dataset is needed only to list the videos used for training. No videos are included.
