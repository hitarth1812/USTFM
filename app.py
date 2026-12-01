import os
import sys
os.environ["PYTHONUNBUFFERED"] = "1"  # Ensure stdout is never buffered
import tempfile
import numpy as np
import cv2
import gradio as gr

# Configure temp directory on D: drive (C: drive is full with 0 bytes free)
custom_tmp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmp")
os.makedirs(custom_tmp_dir, exist_ok=True)
os.environ["GRADIO_TEMP_DIR"] = custom_tmp_dir
os.environ["TF_USE_LEGACY_KERAS"] = "1"
tempfile.tempdir = custom_tmp_dir

from inference import InferencePipeline
from utils import draw_verdict_overlay

# Find available checkpoints
EXCLUDED_CKPTS = {"best_model (11).pt"}
def get_available_checkpoints():
    paths = []
    # check parent dir and current dir
    for d in ["..", "."]:
        if os.path.exists(d):
            for f in os.listdir(d):
                if f.endswith(".pt") and f not in EXCLUDED_CKPTS:
                    paths.append(os.path.normpath(os.path.join(d, f)))
    return sorted(list(set(paths)))

available_ckpts = get_available_checkpoints()
if not available_ckpts:
    raise FileNotFoundError("No .pt checkpoint files found!")

# Cache of loaded pipelines
pipelines = {}

def get_pipeline(ckpt):
    if ckpt not in pipelines:
        # To avoid CUDA OOM, clear other cached pipelines before loading a new one
        pipelines.clear()
        import torch
        torch.cuda.empty_cache()
        pipelines[ckpt] = InferencePipeline(ckpt)
        
        # Threshold Calibration logic
        import json, os
        ckpt_name = os.path.basename(ckpt).replace(".pt", "").replace(" ", "_")
        thresh_cache = f"optimal_threshold_{ckpt_name}.json"
        
        if os.path.exists(thresh_cache):
            pipelines[ckpt].threshold = json.load(open(thresh_cache))["threshold"]
            print(f"[INFO] Loaded calibrated threshold for {ckpt_name}: {pipelines[ckpt].threshold:.4f}")
        else:
            try:
                from inference import calibrate_threshold
                metadata_path = "../data/train/metadata.json"
                if os.path.exists(metadata_path):
                    with open(metadata_path) as f:
                        meta = json.load(f)
                    reals = [k for k, v in meta.items() if v["label"] == "REAL"][:20]
                    fakes = [k for k, v in meta.items() if v["label"] == "FAKE"][:20]
                    val_videos = [os.path.normpath(os.path.join("../data/train", v)) for v in reals + fakes]
                    val_labels = [0]*len(reals) + [1]*len(fakes)
                    
                    print(f"[INFO] Calibrating threshold for {ckpt_name} on {len(val_videos)} validation videos...")
                    opt_thresh = calibrate_threshold(pipelines[ckpt], val_videos, val_labels)
                    pipelines[ckpt].threshold = opt_thresh
                    with open(thresh_cache, "w") as f:
                        json.dump({"threshold": opt_thresh}, f)
                    print(f"[INFO] Saved calibrated threshold: {opt_thresh:.4f}")
            except Exception as e:
                print(f"[WARNING] Threshold calibration failed: {e}. Using default threshold.")
    return pipelines[ckpt]

# Default checkpoint
current_ckpt = available_ckpts[0]
for ckpt in available_ckpts:
    if os.path.basename(ckpt) == "best_model.pt":
        current_ckpt = ckpt
        break

def analyze_video(video_path, ckpt):
    pipe = get_pipeline(ckpt)
    result = pipe.predict_video(video_path)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    out = cv2.VideoWriter(tmp.name, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    color = (0, 0, 255) if result["verdict"] == "FAKE" else (0, 255, 0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.rectangle(frame, (0, 0), (w, h), color, 8)
        label = f"{result['verdict']}  {result['deepfake_probability']:.1%}"
        cv2.putText(frame, label, (15, 40), cv2.FONT_HERSHEY_DUPLEX, 1.2, color, 2)
        out.write(frame)
    cap.release()
    out.release()
    return tmp.name, result["verdict"], f"{result['deepfake_probability']:.1%}"


with gr.Blocks(title="USTFM Deepfake Detector") as demo:
    gr.Markdown("## USTFM — Deepfake Detection Demo")
    
    # Checkpoint selector at the top
    ckpt_select = gr.Dropdown(
        choices=available_ckpts,
        value=current_ckpt,
        label="Select Model Checkpoint"
    )
    
    vid_in = gr.Video(label="Upload Video")
    vid_out = gr.Video(label="Annotated Output")
    verdict_box2 = gr.Label(label="Verdict")
    prob_box2 = gr.Textbox(label="Deepfake Probability")
    btn_vid = gr.Button("Analyze")
    btn_vid.click(analyze_video, [vid_in, ckpt_select], [vid_out, verdict_box2, prob_box2])

# Pre-warm default checkpoint on startup
print(f"[INFO] Pre-warming default model: {current_ckpt}")
get_pipeline(current_ckpt)

demo.launch(server_name="0.0.0.0", server_port=7860)
