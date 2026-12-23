"""Write a weights-only copy of a training checkpoint for release.

The training checkpoint also stores optimizer and gradient-scaler state, which
makes it about three times larger than the weights needed for inference.

    python scripts/export_weights.py --src best_model.pt --dst checkpoints/best_model.pt
"""
import argparse
import hashlib
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser(description="Strip optimizer state from a USTFM checkpoint.")
    ap.add_argument("--src", required=True, help="training checkpoint")
    ap.add_argument("--dst", required=True, help="output path (must not exist)")
    args = ap.parse_args()
    dst = Path(args.dst)
    if dst.exists():
        ap.error(f"{dst} already exists")

    ckpt = torch.load(args.src, map_location="cpu", weights_only=True, mmap=True)
    keep = {k: ckpt[k] for k in ("model_state_dict", "best_auc", "epoch") if k in ckpt}
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(keep, dst)

    digest = hashlib.sha256()
    with open(dst, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    print(f"{dst}: {dst.stat().st_size / 2**20:.1f} MiB, sha256 {digest.hexdigest()}")


if __name__ == "__main__":
    main()
