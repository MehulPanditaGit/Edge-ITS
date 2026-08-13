import cv2
import numpy as np
from typing import Tuple, List

def resize_frame(frame: np.ndarray, target_size: int = 640) -> np.ndarray:
    """Resizes the frame while maintaining aspect ratio, padding if necessary (Letterbox)."""
    h, w = frame.shape[:2]
    scale = target_size / max(h, w)
    if scale != 1.0:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    return frame

def draw_roi(frame: np.ndarray, roi_points: List[Tuple[int, int]], color=(0, 255, 255), thickness=2):
    """Draws a polygon representing a Region of Interest."""
    if not roi_points:
        return frame
    pts = np.array(roi_points, np.int32)
    pts = pts.reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=thickness)
    return frame

def overlay_metrics(frame: np.ndarray, fps: float, frame_id: int):
    """Overlays telemetry on the top-left of the frame."""
    cv2.putText(frame, f"Frame: {frame_id}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return frame