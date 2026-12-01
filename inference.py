import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import torch
import numpy as np
from typing import List, Optional

from model_def import (
    USTFMConfig, UnifiedSpatioTemporalForgeryMamba,
    TemporalSampler, FacialRoIExtractor,
)

AMP_ENABLED = True

# ---------------------------------------------------------------------------
# Mamba SSM inference_params helper
# ---------------------------------------------------------------------------
try:
    from mamba_ssm.utils.generation import InferenceParams
    _MAMBA_SSM_NATIVE = True
except ImportError:
    _MAMBA_SSM_NATIVE = False


def _make_inference_params(model: torch.nn.Module, batch_size: int, seq_len: int, device):
    """
    Pass InferenceParams to each Mamba layer so the SSM uses its recurrent
    (selective-scan) path instead of re-scanning the full sequence each call.
    Only used when mamba_ssm native library is available; otherwise ignored.
    """
    if not _MAMBA_SSM_NATIVE:
        return None
    return InferenceParams(
        max_seqlen=seq_len,
        max_batch_size=batch_size,
    )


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
        pipe = InferencePipeline('best_model.pt')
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
        self.config = USTFMConfig()
        self.model  = UnifiedSpatioTemporalForgeryMamba(self.config)

        ckpt  = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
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
        FIX: No pixel noise. Replicating one frame T times is correct for
        image-mode inference — the BiMamba encoder learns temporal consistency,
        so identical frames produce a valid (conservative) sequence for stills.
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

        # Mamba SSM inference_params — enables O(L) recurrent scan path
        inference_params = _make_inference_params(
            self.model,
            batch_size=1,
            seq_len=self.config.seq_length,
            device=self.device,
        )

        with torch.no_grad():
            use_amp = (self.device == "cuda") and AMP_ENABLED
            with torch.amp.autocast("cuda", enabled=use_amp):
                # Pass inference_params only if the model's forward accepts it
                try:
                    logits = self.model(
                        regions_batch, occ_masks,
                        inference_params=inference_params,
                    )
                except TypeError:
                    # model forward doesn't accept inference_params — safe fallback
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

        # Occluded frames: zero-value pixel (0.0) normalised the same way as real frames
        _zero = torch.zeros(3, 1, 1, dtype=torch.float32)
        _norm_zero = (_zero - mean) / std      # will be (-mean/std) per channel
        defaults = {
            "FF": _norm_zero.expand(3, *cfg.full_face_size).clone(),
            "PE": _norm_zero.expand(3, *cfg.periocular_size).clone(),
            "OF": _norm_zero.expand(3, *cfg.orofacial_size).clone(),
        }

        for frame in frames:
            regions = self.roi_extractor.extract_regions(frame)
            for key in ["FF", "PE", "OF"]:
                if regions[key] is not None:
                    # FIX: normalise as float32 BEFORE stacking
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
