"""USTFM inference: the InferencePipeline class and a single-video command line.

    python inference.py --video clip.mp4 --ckpt checkpoints/best_model.pt
"""
import argparse
import json
import os
from typing import List, Optional

import numpy as np
import torch

from model_def import (
    USTFMConfig, UnifiedSpatioTemporalForgeryMamba,
    TemporalSampler, FacialRoIExtractor,
)

DEFAULT_CKPT = os.environ.get("USTFM_CKPT", "checkpoints/best_model.pt")

AMP_ENABLED = False  # evaluation runs in fp32; the state-space scan is unstable in fp16


def calibrate_threshold(
    pipe: "InferencePipeline",
    val_videos: list,
    val_labels: list,
) -> float:
    """
    Find the optimal decision threshold using Youden's J statistic on a
    held-out validation set.

    Parameters
    ----------
    pipe        : loaded InferencePipeline instance
    val_videos  : list of video file paths (str)
    val_labels  : list of ground-truth labels (1=FAKE, 0=REAL), same order

    Returns
    -------
    float : optimal threshold; assign to pipe.threshold

    Usage
    -----
        pipe = InferencePipeline('checkpoints/best_model.pt')
        pipe.threshold = calibrate_threshold(pipe, val_videos, val_labels)
    """
    from sklearn.metrics import roc_curve
    probs = [pipe.predict_video(v)["deepfake_probability"] for v in val_videos]
    fpr, tpr, thresholds = roc_curve(val_labels, probs)
    optimal_idx = int(np.argmax(tpr - fpr))          # Youden's J
    optimal_thr = float(thresholds[optimal_idx])
    print(f"[calibrate] optimal threshold = {optimal_thr:.4f} "
          f"(TPR={tpr[optimal_idx]:.3f}, FPR={fpr[optimal_idx]:.3f})")
    return optimal_thr


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class InferencePipeline:
    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[str] = None,
        threshold: float = 0.5,
    ):
        # ── device selection ───────────────────────────────────────────────
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device    = device
        self.threshold = threshold

        # ── model ─────────────────────────────────────────────────────────
        self.config = USTFMConfig(pretrained_backbones=False)
        self.model  = UnifiedSpatioTemporalForgeryMamba(self.config)

        ckpt  = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        state = ckpt.get("model_state_dict", ckpt)
        # strip torch.compile prefix
        state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.eval().to(self.device)

        # Load saved threshold if checkpoint includes one (set during training eval)
        if "optimal_threshold" in ckpt:
            self.threshold = float(ckpt["optimal_threshold"])
            print(f"[INFO] Threshold loaded from checkpoint: {self.threshold:.4f}")

        # ── preprocessors ─────────────────────────────────────────────────
        self.sampler       = TemporalSampler(self.config, random_sample=False)
        self.roi_extractor = FacialRoIExtractor(self.config)

        print(f"[INFO] InferencePipeline ready on {self.device} "
              f"| T={self.config.num_frames} | threshold={self.threshold}")

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------
    def predict_video(self, video_path: str) -> dict:
        frames = self.sampler.sample_frames(video_path)
        return self._run_frames(frames)

    def predict_image(self, image: np.ndarray) -> dict:
        """
        Score a still image by repeating it T times. The model was trained and
        evaluated on videos only, so the paper reports no results for this mode.
        """
        frames = [image.copy() for _ in range(self.config.num_frames)]
        return self._run_frames(frames)

    def predict_batch(self, inputs: List) -> List[dict]:
        """
        Run inference on a list of images (np.ndarray) or video paths (str).
        Re-uses the same model without reloading — efficient for Gradio loops.
        """
        return [
            self.predict_video(x) if isinstance(x, str) else self.predict_image(x)
            for x in inputs
        ]

    # -----------------------------------------------------------------------
    # Core
    # -----------------------------------------------------------------------
    def _run_frames(self, frames: List[np.ndarray]) -> dict:
        regions_batch, occ_masks = self._preprocess(frames)

        with torch.no_grad():
            use_amp = (self.device == "cuda") and AMP_ENABLED
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = self.model(regions_batch, occ_masks)

        prob = torch.sigmoid(logits).item()
        return {
            "deepfake_probability": round(prob, 4),
            "verdict":              "FAKE" if prob > self.threshold else "REAL",
            "confidence":           round(max(prob, 1.0 - prob), 4),
        }

    # -----------------------------------------------------------------------
    # Preprocessing
    # -----------------------------------------------------------------------
    def _preprocess(self, frames: List[np.ndarray]):
        cfg = self.config
        stacks = {"FF": [], "PE": [], "OF": []}
        occ    = {"FF": [], "PE": [], "OF": []}

        mean = torch.tensor(cfg.imagenet_mean, dtype=torch.float32).view(3, 1, 1)
        std  = torch.tensor(cfg.imagenet_std,  dtype=torch.float32).view(3, 1, 1)

        # Occluded regions: plain zeros AFTER normalisation, as in training
        # (notebooks/USTM_ORIGINAL.ipynb, DeepfakeVideoDataset.__getitem__).
        defaults = {
            "FF": torch.zeros(3, *cfg.full_face_size),
            "PE": torch.zeros(3, *cfg.periocular_size),
            "OF": torch.zeros(3, *cfg.orofacial_size),
        }

        for frame in frames:
            regions = self.roi_extractor.extract_regions(frame)
            for key in ["FF", "PE", "OF"]:
                if regions[key] is not None:
                    # normalise as float32 before stacking
                    t = regions[key].float()           # (3, H, W) in [0, 1]
                    t = (t - mean) / std               # ImageNet normalised
                    stacks[key].append(t)
                    occ[key].append(False)
                else:
                    stacks[key].append(defaults[key])
                    occ[key].append(True)

        regs  = {}
        masks = {}
        for k in ["FF", "PE", "OF"]:
            # (1, T, 3, H, W)
            regs[k]  = torch.stack(stacks[k]).unsqueeze(0).to(self.device)
            masks[k] = torch.tensor(occ[k], dtype=torch.bool).unsqueeze(0).to(self.device)

        return regs, masks


def main():
    ap = argparse.ArgumentParser(description="Score one video with USTFM.")
    ap.add_argument("--video", required=True, help="path to the video file")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT,
                    help="checkpoint path (default: $USTFM_CKPT or %(default)s)")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: auto)")
    ap.add_argument("--threshold", type=float, default=0.5, help="FAKE if probability > threshold")
    args = ap.parse_args()
    for path, name in ((args.video, "video"), (args.ckpt, "checkpoint")):
        if not os.path.isfile(path):
            ap.error(f"{name} not found: {path}")
    pipe = InferencePipeline(args.ckpt, device=args.device, threshold=args.threshold)
    print(json.dumps({"video": args.video, **pipe.predict_video(args.video)}, indent=2))


if __name__ == "__main__":
    main()
