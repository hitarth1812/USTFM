"""Gradio web demo for USTFM.

    python app.py --ckpt checkpoints/best_model.pt
"""
import argparse
import json
import os
import tempfile
from pathlib import Path

import cv2
import gradio as gr

from inference import DEFAULT_CKPT, InferencePipeline
from utils import draw_verdict_overlay


def load_threshold(ckpt: str) -> float:
    """Read optimal_threshold_<checkpoint>.json next to this file; default 0.5."""
    path = Path(__file__).resolve().parent / f"optimal_threshold_{Path(ckpt).stem}.json"
    return float(json.loads(path.read_text())["threshold"]) if path.is_file() else 0.5


def build_demo(pipe: InferencePipeline) -> gr.Blocks:
    def analyze_video(video_path):
        if not video_path:
            raise gr.Error("Please upload a video first.")
        result = pipe.predict_video(video_path)
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fd, out_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            out.write(draw_verdict_overlay(frame, result))
        cap.release()
        out.release()
        return out_path, result["verdict"], f"{result['deepfake_probability']:.1%}"

    with gr.Blocks(title="USTFM Deepfake Detector") as demo:
        gr.Markdown(
            "## USTFM: Deepfake Detection Demo\n"
            "Research demo. The model transfers poorly to manipulation methods it was not "
            "trained on, so do not treat its output as proof that a video is real or fake."
        )
        vid_in = gr.Video(label="Upload Video")
        vid_out = gr.Video(label="Annotated Output")
        verdict = gr.Label(label="Verdict")
        prob = gr.Textbox(label="Deepfake Probability")
        gr.Button("Analyze").click(analyze_video, [vid_in], [vid_out, verdict, prob])
    return demo


def main():
    ap = argparse.ArgumentParser(description="USTFM web demo.")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT,
                    help="checkpoint path (default: $USTFM_CKPT or %(default)s)")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: auto)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="decision threshold (default: optimal_threshold_<ckpt>.json, else 0.5)")
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to accept remote connections")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    if not os.path.isfile(args.ckpt):
        ap.error(f"checkpoint not found: {args.ckpt}")
    threshold = load_threshold(args.ckpt) if args.threshold is None else args.threshold
    pipe = InferencePipeline(args.ckpt, device=args.device, threshold=threshold)
    build_demo(pipe).launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
