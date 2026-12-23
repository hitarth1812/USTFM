"""USTFM architecture, frame sampling and facial-region extraction."""
import math
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# State-space backend. "auto" uses the CUDA package mamba-ssm when it can be
# imported and the pure-PyTorch port (MambaRef) otherwise. Set USTFM_SSM=ref to
# force the port, for example to run on CPU on a machine that has mamba-ssm.
# USTFM_SSM=simple selects an older simplified SSM with a different parameter
# layout; the released checkpoint does not load into it.
SSM_BACKEND = os.environ.get("USTFM_SSM", "auto")
MAMBA_AVAILABLE = False
if SSM_BACKEND == "auto":
    try:
        from mamba_ssm import Mamba
        MAMBA_AVAILABLE = True
    except ImportError:
        pass

LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


@dataclass
class USTFMConfig:
    num_frames: int = 16
    full_face_size: Tuple[int, int] = (224, 224)
    periocular_size: Tuple[int, int] = (112, 224)
    orofacial_size: Tuple[int, int] = (112, 112)
    d_model: int = 512
    spatial_feat_dim: int = 512
    spectral_feat_dim: int = 512
    joint_dim: int = 1024
    num_regions: int = 3
    seq_length: int = 48
    mamba_d_state: int = 16
    mamba_d_conv: int = 4
    mamba_expand: int = 2
    num_mamba_layers: int = 4
    cls_hidden: int = 256
    cls_dropout: float = 0.5
    imagenet_mean: Tuple[float, ...] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, ...] = (0.229, 0.224, 0.225)
    shared_stems: bool = False
    rgb_only: bool = False
    srm_only: bool = False
    # ImageNet initialisation. Training needs it; inference overwrites every
    # weight from the checkpoint, so it can skip the download.
    pretrained_backbones: bool = True

    def __post_init__(self):
        self.seq_length = self.num_regions * self.num_frames


class TemporalSampler:
    def __init__(self, config, random_sample: bool = False):
        self.random_sample = random_sample
        self.T = config.num_frames

    def sample_frames(self, video_path: str) -> List[np.ndarray]:
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            frames = []
            try:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            finally:
                cap.release()
            if len(frames) == 0:
                raise ValueError(f"No frames extracted from {video_path}")
            total = len(frames)
            if total < self.T:
                while len(frames) < self.T:
                    frames.append(frames[-1])
            elif total > self.T:
                if self.random_sample:
                    import random
                    indices = sorted(random.sample(range(total), self.T))
                else:
                    indices = np.linspace(0, total - 1, self.T, dtype=int).tolist()
                frames = [frames[i] for i in indices]
            return frames[:self.T]

        if total < self.T:
            indices = list(range(total)) + [total - 1] * (self.T - total)
        elif self.random_sample:
            import random
            indices = sorted(random.sample(range(total), self.T))
        else:
            indices = np.linspace(0, total - 1, self.T, dtype=int).tolist()

        frames = []
        try:
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                elif frames:
                    frames.append(frames[-1])
        finally:
            cap.release()

        if len(frames) == 0:
            raise ValueError(f"No frames extracted from {video_path}")
        while len(frames) < self.T:
            frames.append(frames[-1])
        return frames[:self.T]


class FacialRoIExtractor:
    _PE_LANDMARKS = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 168, 4]
    _MOUTH_LANDMARKS = list(range(61, 92))

    def __init__(self, config: USTFMConfig):
        self.ff_size = config.full_face_size
        self.pe_size = config.periocular_size
        self.of_size = config.orofacial_size

        # Lazy import MediaPipe here (not at module level) to avoid deadlock with TensorFlow
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
            self._mp = mp
            self._mp_python = mp_python
            self._mp_vision = mp_vision
            self._mediapipe_available = True
        except Exception as e:
            print(f"[WARN] MediaPipe import failed: {e}")
            self._mediapipe_available = False
            self._mp = None
            self._mp_python = None
            self._mp_vision = None

        model_path = os.environ.get("USTFM_LANDMARKER") or str(
            Path(__file__).resolve().parent / "face_landmarker.task"
        )
        if not os.path.exists(model_path):
            print(f"[INFO] Downloading face_landmarker.task to {model_path} ...")
            try:
                urllib.request.urlretrieve(LANDMARKER_URL, model_path)
            except Exception as e:
                print(f"[WARN] Failed to download face_landmarker.task: {e}")
                print("[WARN] Only the Haar and full-frame fallbacks will be used.")
                model_path = None
        if self._mediapipe_available and model_path is not None and os.path.exists(model_path):
            opts = self._mp_vision.FaceLandmarkerOptions(
                base_options=self._mp_python.BaseOptions(model_asset_path=model_path),
                num_faces=1,
                min_face_detection_confidence=0.5,
            )
            self.landmarker = self._mp_vision.FaceLandmarker.create_from_options(opts)
        else:
            self.landmarker = None

        # Haar fallback, as used in training (notebooks/USTM_ORIGINAL.ipynb)
        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def _detect(self, frame: np.ndarray):
        if self.landmarker is None:
            return None
        h, w = frame.shape[:2]
        img = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(frame, dtype=np.uint8)
        )
        result = self.landmarker.detect(img)
        if result.face_landmarks:
            lm = result.face_landmarks[0]
            xs = [int(p.x * w) for p in lm]
            ys = [int(p.y * h) for p in lm]
            return xs, ys
        return None

    def extract_regions(
        self,
        frame: np.ndarray,
        bbox=None,
        landmarks=None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        # Fallback single-frame logic when no sequence tracker metadata is passed
        if landmarks is not None:
            xs, ys = landmarks
            return self._extract_from_landmarks(frame, xs, ys)
        
        # Matches training (notebooks/USTM_ORIGINAL.ipynb): MediaPipe landmarks,
        # else Haar face box -> FF only, PE/OF marked occluded (None).
        h, w = frame.shape[:2]
        try:
            det = self._detect(frame)
            if det is not None:
                return self._extract_from_landmarks(frame, det[0], det[1])

            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            faces = self._face_cascade.detectMultiScale(gray, 1.1, 4)
            if len(faces) > 0:
                x, y, wf, hf = max(faces, key=lambda f: f[2] * f[3])
                x1, y1, x2, y2 = x, y, x + wf, y + hf
            else:
                x1, y1, x2, y2 = 0, 0, w, h
            bw, bh = x2 - x1, y2 - y1
            exp = 0.1
            ff_crop = frame[
                max(0, int(y1 - bh * exp)):min(h, int(y2 + bh * exp)),
                max(0, int(x1 - bw * exp)):min(w, int(x2 + bw * exp))
            ]
            ff = torch.from_numpy(
                cv2.resize(ff_crop, (self.ff_size[1], self.ff_size[0]))
            ).permute(2, 0, 1).float() / 255.0
            return {'FF': ff, 'PE': None, 'OF': None}
        except Exception as e:
            print(f"[WARN] FacialRoIExtractor error: {e}")
            full = cv2.resize(frame, (self.ff_size[1], self.ff_size[0]))
            return {
                'FF': torch.from_numpy(full).permute(2, 0, 1).float() / 255.0,
                'PE': None,
                'OF': None,
            }

    def _extract_from_landmarks(self, frame: np.ndarray, xs: List[int], ys: List[int]) -> Dict[str, Optional[torch.Tensor]]:
        h, w = frame.shape[:2]
        regions: Dict[str, Optional[torch.Tensor]] = {}
        
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        bw, bh = x2 - x1, y2 - y1
        exp = 0.1
        ff_crop = frame[
            max(0, int(y1 - bh * exp)):min(h, int(y2 + bh * exp)),
            max(0, int(x1 - bw * exp)):min(w, int(x2 + bw * exp))
        ]
        if ff_crop.size > 0:
            regions['FF'] = torch.from_numpy(
                cv2.resize(ff_crop, (self.ff_size[1], self.ff_size[0]))
            ).permute(2, 0, 1).float() / 255.0
        else:
            regions['FF'] = None

        # If it's a full landmark set (length 468/478 from MediaPipe) we can extract PE/OF
        if len(xs) > 150:
            pe_xs = [xs[i] for i in self._PE_LANDMARKS if i < len(xs)]
            pe_ys = [ys[i] for i in self._PE_LANDMARKS if i < len(ys)]
            if pe_xs:
                pe_crop = frame[
                    max(0, min(pe_ys)):min(h, max(pe_ys)),
                    max(0, min(pe_xs)):min(w, max(pe_xs))
                ]
                regions['PE'] = (
                    torch.from_numpy(
                        cv2.resize(pe_crop, (self.pe_size[1], self.pe_size[0]))
                    ).permute(2, 0, 1).float() / 255.0
                    if pe_crop.size > 0 else None
                )
            else:
                regions['PE'] = None

            mouth_xs = [xs[i] for i in self._MOUTH_LANDMARKS if i < len(xs)]
            if mouth_xs:
                y_top = ys[2] if len(ys) > 2 else min(ys)
                y_bottom = ys[152] if len(ys) > 152 else max(ys)
                of_crop = frame[
                    max(0, y_top):min(h, y_bottom),
                    max(0, min(mouth_xs)):min(w, max(mouth_xs))
                ]
                regions['OF'] = (
                    torch.from_numpy(
                        cv2.resize(of_crop, (self.of_size[1], self.of_size[0]))
                    ).permute(2, 0, 1).float() / 255.0
                    if of_crop.size > 0 else None
                )
            else:
                regions['OF'] = None
        else:
            regions['PE'] = None
            regions['OF'] = None

        for k in ['FF', 'PE', 'OF']:
            regions.setdefault(k, None)
        return regions


class SRMFilter(nn.Module):
    """Fixed high-pass bank: 30 filters applied to each RGB channel (90 outputs).

    The base kernels are symmetric under rotation, so the bank holds three
    distinct kernels, each repeated ten times (Section 3.2 of the paper).
    """
    def __init__(self):
        super().__init__()
        kernels = self._build_srm_kernels()
        self.register_buffer('weight', kernels)

    def _build_srm_kernels(self):
        srm = []
        f1 = [[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]]
        f2 = [[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]]
        f3 = [[0, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 1, -4, 1, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]]
        base = [f1, f2, f3]
        for b in base:
            k = np.array(b, dtype=np.float32)
            k /= (np.abs(k).sum() + 1e-6)
            for _ in range(10):
                srm.append(k.copy())
                k = np.rot90(k)
        srm = srm[:30]
        t = torch.tensor(np.stack(srm), dtype=torch.float32).unsqueeze(1)
        return t

    def forward(self, x):
        B, C, H, W = x.shape
        out = []
        for c in range(C):
            ch = x[:, c:c + 1, :, :]
            r = F.conv2d(ch, self.weight, padding=2)
            out.append(r)
        return torch.cat(out, dim=1)


class FasterViT0Backbone(nn.Module):
    def __init__(self, pretrained=True, out_dim=512):
        super().__init__()
        from fastervit import create_model as fastervit_create_model
        self.model = fastervit_create_model(
            'faster_vit_0_224',
            pretrained=pretrained,
            num_classes=0,
            strict=False,
        )
        in_features = 512
        self.proj = nn.Identity() if in_features == out_dim else nn.Linear(in_features, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        return self.proj(self.model(x))


SpatialBackbone = FasterViT0Backbone


class SpectralBackbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.srm = SRMFilter()
        self.adapter = nn.Conv2d(90, 3, kernel_size=1, bias=False)
        with torch.no_grad():
            self.adapter.weight.zero_()
            for out_ch in range(3):
                start = out_ch * 30
                self.adapter.weight[out_ch, start:start + 30, 0, 0] = 1.0 / 30.0
        for param in self.adapter.parameters():
            param.requires_grad = False
        self.backbone = FasterViT0Backbone(pretrained=pretrained, out_dim=512)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        srm_feats = self.srm(x)
        adapted = self.adapter(srm_feats)
        return self.backbone(adapted)


class HeterogeneousFeatureStem(nn.Module):
    def __init__(self, config: USTFMConfig):
        super().__init__()
        self.config = config
        self.region_names = ["FF", "PE", "OF"]
        self.shared_stems = getattr(config, 'shared_stems', False)
        self.rgb_only = getattr(config, 'rgb_only', False)
        self.srm_only = getattr(config, 'srm_only', False)
        if self.shared_stems:
            self.spatial_stem = FasterViT0Backbone(pretrained=config.pretrained_backbones, out_dim=config.spatial_feat_dim)
            self.spectral_stem = SpectralBackbone(config.pretrained_backbones)
        else:
            self.spatial_stems = nn.ModuleDict(
                {name: FasterViT0Backbone(pretrained=config.pretrained_backbones, out_dim=config.spatial_feat_dim) for name in self.region_names}
                if not self.srm_only else {}
            )
            self.spectral_stems = nn.ModuleDict(
                {name: SpectralBackbone(config.pretrained_backbones) for name in self.region_names}
                if not self.rgb_only else {}
            )
        in_dim = config.spatial_feat_dim if (self.rgb_only or self.srm_only) else config.joint_dim
        self.projections = nn.ModuleDict(
            {
                name: nn.Linear(in_dim, config.d_model)
                for name in self.region_names
            }
        )
        self.occlusion_embedding = nn.Parameter(
            torch.randn(1, config.d_model) * 0.02
        )

    def forward(
        self, regions: Dict[str, Optional[torch.Tensor]]
    ) -> Dict[str, torch.Tensor]:
        tokens: Dict[str, torch.Tensor] = {}
        for name in self.region_names:
            region_input = regions.get(name)
            if region_input is None:
                batch_size = next(
                    v.shape[0] for v in regions.values() if v is not None
                )
                tokens[name] = self.occlusion_embedding.expand(batch_size, -1).clone()
            else:
                if self.shared_stems:
                    f_rgb = self.spatial_stem(region_input)
                    f_freq = self.spectral_stem(region_input)
                    joint = torch.cat([f_rgb, f_freq], dim=1)
                    tokens[name] = self.projections[name](joint)
                elif self.rgb_only:
                    feat = self.spatial_stems[name](region_input)
                    tokens[name] = self.projections[name](feat)
                elif self.srm_only:
                    feat = self.spectral_stems[name](region_input)
                    tokens[name] = self.projections[name](feat)
                else:
                    f_rgb = self.spatial_stems[name](region_input)
                    f_freq = self.spectral_stems[name](region_input)
                    joint = torch.cat([f_rgb, f_freq], dim=1)
                    tokens[name] = self.projections[name](joint)
        return tokens


class SpatioTemporalSequenceBuilder(nn.Module):
    def __init__(self, config: USTFMConfig):
        super().__init__()
        self.config = config
        self.pos_encoding = nn.Parameter(
            torch.randn(1, config.seq_length, config.d_model) * 0.02
        )

    def forward(
        self, frame_tokens: List[Dict[str, torch.Tensor]]
    ) -> torch.Tensor:
        sequence: List[torch.Tensor] = []
        for t in range(len(frame_tokens)):
            for region_name in ["FF", "PE", "OF"]:
                token = frame_tokens[t][region_name]
                sequence.append(token.unsqueeze(1))
        seq = torch.cat(sequence, dim=1)
        assert seq.size(1) <= self.pos_encoding.size(1), (
            f"Sequence length {seq.size(1)} exceeds pos_encoding size "
            f"{self.pos_encoding.size(1)}. Rebuild pos_encoding for this T."
        )
        pos = self.pos_encoding[:, :seq.size(1), :]
        seq = seq + pos
        return seq


class MambaRef(nn.Module):
    """Pure-PyTorch port of mamba_ssm.Mamba (same parameter names/shapes),
    so checkpoints trained with the official CUDA package load on CPU/Windows."""
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank="auto"):
        super().__init__()
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                groups=self.d_inner, padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, hidden_states):
        L = hidden_states.shape[1]
        x, z = self.in_proj(hidden_states).chunk(2, dim=-1)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :L]).transpose(1, 2)
        dt, Bm, Cm = torch.split(self.x_proj(x), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt))  # dt_proj bias == delta_bias
        A = -torch.exp(self.A_log.float())
        dA = torch.exp(delta.unsqueeze(-1) * A)
        dBu = delta.unsqueeze(-1) * Bm.unsqueeze(2) * x.unsqueeze(-1)
        h = torch.zeros(x.shape[0], self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(L):
            h = dA[:, t] * h + dBu[:, t]
            ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1))
        y = torch.stack(ys, dim=1) + x * self.D
        y = y * F.silu(z)
        return self.out_proj(y)


class SelectiveSSM(nn.Module):
    """Simplified Selective SSM fallback without an internal residual.
    The residual is applied at BidirectionalMambaBlock level
    to match mamba_ssm.Mamba behaviour.
    """
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand
        self.in_proj  = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.conv1d   = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv, padding=d_conv - 1,
            groups=self.d_inner, bias=True,
        )
        self.x_proj  = nn.Linear(self.d_inner, d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        A = (torch.arange(1, d_state + 1, dtype=torch.float32)
             .unsqueeze(0).expand(self.d_inner, -1))
        self.A_log = nn.Parameter(torch.log(A))
        self.D     = nn.Parameter(torch.ones(self.d_inner))
        self.norm  = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm(x)
        B, L, _ = x_norm.shape
        xz = self.in_proj(x_norm)
        x_path, z = xz.chunk(2, dim=-1)
        x_conv = self.conv1d(x_path.transpose(1, 2))[:, :, :L].transpose(1, 2)
        x_conv = F.silu(x_conv)
        ssm_params = self.x_proj(x_conv)
        B_param, C_param = ssm_params.chunk(2, dim=-1)
        dt = F.softplus(self.dt_proj(x_conv))
        A  = -torch.exp(self.A_log)
        y  = self._selective_scan(x_conv, dt, A, B_param, C_param)
        y  = y + x_conv * self.D.unsqueeze(0).unsqueeze(0)
        y  = y * F.silu(z)
        return self.out_proj(y)

    def _selective_scan(self, x, dt, A, B, C) -> torch.Tensor:
        batch_sz, L, d_inner = x.shape
        d_state = A.shape[1]
        A_bar = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        B_bar = dt.unsqueeze(-1) * B.unsqueeze(2)
        y_out = torch.zeros(batch_sz, L, d_inner, device=x.device, dtype=x.dtype)
        h     = torch.zeros(batch_sz, d_inner, d_state, device=x.device, dtype=x.dtype)
        for t in range(L):
            h = A_bar[:, t] * h + B_bar[:, t] * x[:, t].unsqueeze(-1)
            y_out[:, t] = (h * C[:, t].unsqueeze(1)).sum(-1)
        return y_out


class BidirectionalMambaBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.d_model
        SSMClass = Mamba if MAMBA_AVAILABLE else (SelectiveSSM if SSM_BACKEND == 'simple' else MambaRef)
        kwargs = dict(d_model=d, d_state=config.mamba_d_state,
                      d_conv=config.mamba_d_conv, expand=config.mamba_expand)
        self.forward_ssm = SSMClass(**kwargs)
        self.backward_ssm = SSMClass(**kwargs)
        self.fusion_proj = nn.Linear(2 * d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fwd_out = self.forward_ssm(x)
        x_rev = torch.flip(x, dims=[1])
        bwd_out = torch.flip(self.backward_ssm(x_rev), dims=[1])
        fused = self.fusion_proj(torch.cat([fwd_out, bwd_out], dim=-1))
        fused = self.norm(fused)
        return fused + x


class BidirectionalMambaEncoder(nn.Module):
    def __init__(self, config: USTFMConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                BidirectionalMambaBlock(config)
                for _ in range(config.num_mamba_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.final_norm(x)


class ClassificationHead(nn.Module):
    def __init__(self, config: USTFMConfig):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(config.d_model, config.cls_hidden),
            nn.SiLU(),
            nn.Dropout(p=config.cls_dropout),
            nn.Linear(config.cls_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class UnifiedSpatioTemporalForgeryMamba(nn.Module):
    def __init__(self, config: Optional[USTFMConfig] = None):
        super().__init__()
        if config is None:
            config = USTFMConfig()
        self.config = config
        self.feature_stems = HeterogeneousFeatureStem(config)
        self.sequence_builder = SpatioTemporalSequenceBuilder(config)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        self.encoder = BidirectionalMambaEncoder(config)
        self.classifier = ClassificationHead(config)

    def forward(
        self,
        region_sequences: Dict[str, torch.Tensor],
        occlusion_masks: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        B = region_sequences["FF"].shape[0]
        T = region_sequences["FF"].shape[1]
        frame_tokens: List[Dict[str, torch.Tensor]] = []
        for t in range(T):
            regions_t: Dict[str, Optional[torch.Tensor]] = {}
            for name in ["FF", "PE", "OF"]:
                frame_region = region_sequences[name][:, t]
                regions_t[name] = frame_region
            tokens_t = self.feature_stems(regions_t)
            for name in ["FF", "PE", "OF"]:
                if occlusion_masks is not None and name in occlusion_masks:
                    mask = occlusion_masks[name][:, t]
                    tokens_t[name] = torch.where(
                        mask.unsqueeze(-1),
                        self.feature_stems.occlusion_embedding.expand(B, -1).clone(),
                        tokens_t[name]
                    )
            frame_tokens.append(tokens_t)
        sequence = self.sequence_builder(frame_tokens)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        sequence = torch.cat((sequence, cls_tokens), dim=1)
        encoded = self.encoder(sequence)
        video_descriptor = encoded[:, -1]
        logit = self.classifier(video_descriptor)
        return logit
