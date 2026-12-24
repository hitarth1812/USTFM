"""Check the extension points listed in the article: each variant must complete a forward pass through the unchanged
network interface. The variants are untrained, so only shapes and parameter counts are meaningful.
Usage: python extension_points.py <code dir> [variant ...]"""
import sys
sys.path.insert(0, sys.argv[1])
import torch, torch.nn as nn, model_def as M

def config(**kw): return M.UnifiedSpatioTemporalForgeryMamba(M.USTFMConfig(pretrained_backbones=False, **kw))
class OtherFilters(M.SRMFilter):
    """Replace the fixed bank by 30 random zero-mean 5x5 kernels."""
    def _build_srm_kernels(self):
        k = torch.randn(30, 1, 5, 5, generator=torch.Generator().manual_seed(0)); return k - k.mean((2, 3), keepdim=True)
def filters():
    old = M.SRMFilter; M.SRMFilter = OtherFilters
    try: return config()
    finally: M.SRMFilter = old
def encoder():
    m = config(); m.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(512, 8, 1024, batch_first=True), 4); return m
VARIANTS = {"default": config, "rgb_only": lambda: config(rgb_only=True), "srm_only": lambda: config(srm_only=True),
            "shared_stems": lambda: config(shared_stems=True), "num_mamba_layers=2": lambda: config(num_mamba_layers=2),
            "num_frames=8": lambda: config(num_frames=8), "other filter bank": filters, "transformer encoder": encoder}
for name in sys.argv[2:] or VARIANTS:
    torch.manual_seed(0); m = VARIANTS[name]().eval(); T = m.config.num_frames; c = m.config
    x = {k: torch.randn(1, T, 3, *s) for k, s in (("FF", c.full_face_size), ("PE", c.periocular_size), ("OF", c.orofacial_size))}
    o = {k: torch.zeros(1, T, dtype=torch.bool) for k in x}; o["PE"][0, 0] = True
    with torch.no_grad(): y = m(x, o)
    assert y.shape == (1, 1) and torch.isfinite(y).all()
    print(f"{name:22}{sum(p.numel() for p in m.parameters()) / 1e6:7.1f} M parameters  output {tuple(y.shape)}  ok", flush=True)
