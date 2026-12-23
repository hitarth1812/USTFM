# Notebooks

| Notebook | Purpose | Saved outputs |
|---|---|---|
| `USTM_ORIGINAL.ipynb` | Training run behind the paper's checkpoint. Epoch 10 was selected (validation ROC-AUC 0.9846). | Yes; the log ends during epoch 11 |
| `eval_celebdf_ustm-results.ipynb` | Evaluation on the 200-video random test split (ROC-AUC 0.9930). | Yes |

Both need a CUDA GPU and `mamba-ssm`, and assume the package versions of the hosted notebook environment they ran in.

Set these environment variables before running:

| Variable | Default |
|---|---|
| `CELEBDF_ROOT` | `data/Celeb-DF-v2` |
| `FASTERVIT_WEIGHTS` | `faster_vit_0.pth.tar` (downloaded if absent) |
| `CHECKPOINTS_DIR` | `checkpoints` |

**Changes made for release.** Account-specific paths were replaced in the code and in the saved outputs, and a fallback that generated random placeholder samples when no dataset was found now raises an error. Saved metrics and logs are otherwise unchanged. The edited notebooks have not been rerun.
