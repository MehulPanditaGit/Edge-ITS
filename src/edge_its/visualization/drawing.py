import cv2
import numpy as np
from typing import List
from edge_its.data_contracts import Detection

def draw_detections(frame: np.ndarray, detections: List[Detection], color=(0, 255, 0)) -> np.ndarray:
    """Draws bounding boxes and labels for a list of Detections."""
    for det in detections:
        x1, y1, x2, y2 = map(int, det.bbox_xyxy)
        
        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Prepare label
        label = f"{det.class_name} {det.confidence:.2f}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        
        # Draw background rectangle for text visibility
        cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), color, -1)
        cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
    return frame

def overlay_ai_metrics(frame: np.ndarray, fps: float, frame_id: int, infer_ms: float):
    """Overlays FPS and AI Latency."""
    cv2.putText(frame, f"Frame: {frame_id}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"Pipeline FPS: {fps:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"AI Latency: {infer_ms:.1f} ms", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return frame

def draw_tracks(frame: np.ndarray, tracks: List['TrackedObject'], color=(255, 0, 0)) -> np.ndarray:
    """Draws bounding boxes, persistent IDs, and trajectory history."""
    for track in tracks:
        x1, y1, x2, y2 = map(int, track.bbox_xyxy)
        
        # We can generate pseudo-random colors based on Track ID for visual distinction
        np.random.seed(track.track_id)
        b, g, r = np.random.randint(50, 255, size=3)
        track_color = (int(b), int(g), int(r))
        
        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), track_color, 2)
        
        # Draw ID and Class
        label = f"ID: {track.track_id} {track.class_name}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), track_color, -1)
        cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw anchor point
        cx, cy = map(int, track.anchor_point)
        cv2.circle(frame, (cx, cy), 4, track_color, -1)
        
        # Draw trajectory history
        if len(track.history) > 1:
            pts = np.array(track.history, np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], isClosed=False, color=track_color, thickness=2)
            
    return frame

def draw_analytics(frame: np.ndarray, engine: 'TrafficAnalyticsEngine', active_intrusions: set) -> np.ndarray:
    """Overlays analytics geometry and scoreboards on the frame."""
    
    # 1. Draw ROI Polygon
    if engine.roi:
        pts = np.array(engine.roi, np.int32).reshape((-1, 1, 2))
        # Color red if anyone is inside, else green
        roi_color = (0, 0, 255) if len(active_intrusions) > 0 else (0, 255, 0)
        cv2.polylines(frame, [pts], isClosed=True, color=roi_color, thickness=2)
        cv2.putText(frame, "ROI", engine.roi[0], cv2.FONT_HERSHEY_SIMPLEX, 0.6, roi_color, 2)
        
    # 2. Draw Counting Line
    if engine.line:
        p1, p2 = engine.line
        cv2.line(frame, p1, p2, (255, 0, 255), 3)
        cv2.putText(frame, "A", p1, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        cv2.putText(frame, "B", p2, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

    # 3. Draw Scoreboard
    h, w = frame.shape[:2]
    scoreboard_x = w - 200
    y_offset = 30
    
    cv2.rectangle(frame, (scoreboard_x - 10, 10), (w - 10, 120), (0, 0, 0), -1)
    cv2.putText(frame, "TRAFFIC COUNTS", (scoreboard_x, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    y_offset += 25
    cv2.putText(frame, f"IN : {engine.counts['dir_in']}", (scoreboard_x, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    y_offset += 25
    cv2.putText(frame, f"OUT: {engine.counts['dir_out']}", (scoreboard_x, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    y_offset += 25
    for cls, count in engine.counts["classes"].items():
        cv2.putText(frame, f"{cls}: {count}", (scoreboard_x, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_offset += 20
        
    return frame

def draw_masks(frame: np.ndarray, tracks: List['TrackedObject'], alpha: float = 0.5) -> np.ndarray:
    """Draws alpha-blended instance segmentation masks."""
    # Create a copy for alpha blending
    overlay = frame.copy()
    
    drawn = False
    for track in tracks:
        if track.mask is not None and len(track.mask) > 0:
            drawn = True
            # Mask is a polygon array of (N, 2)
            pts = np.array(track.mask, np.int32)
            
            # Generate stable color based on Track ID
            np.random.seed(track.track_id)
            b, g, r = np.random.randint(50, 255, size=3)
            color = (int(b), int(g), int(r))
            
            # Draw filled polygon on the overlay
            cv2.fillPoly(overlay, [pts], color)
            
    # Only compute weighted blend if we actually drew something (performance optimization)
    if drawn:
        return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
    return frame