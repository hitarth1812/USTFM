import cv2
import numpy as np


def draw_verdict_overlay(frame: np.ndarray, result: dict) -> np.ndarray:
    color = (0, 0, 255) if result["verdict"] == "FAKE" else (0, 255, 0)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), color, 8)
    label = f"{result['verdict']}  {result['deepfake_probability']:.1%}"
    cv2.putText(frame, label, (15, 40), cv2.FONT_HERSHEY_DUPLEX, 1.2, color, 2)
    return frame
