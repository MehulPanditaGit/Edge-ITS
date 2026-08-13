import cv2
import numpy as np
from typing import Tuple, List, Dict
from edge_its.data_contracts import TrackedObject

class AITrajectoryGeometryEstimator:
    """
    AI-Driven Geometry Estimator:
    1. Uses vehicle tracking trajectories to dynamically position the counting line 
       directly across the path where vehicles are actively driving.
    2. Detects genuine green vegetation/footpaths. Returns EMPTY list [] if no green patch exists!
    """
    def __init__(self, frame_shape: Tuple[int, int]):
        self.height, self.width = frame_shape[:2]
        self.accumulated_y_coords: List[float] = []
        self.accumulated_x_coords: List[float] = []

    def update_with_tracks(self, tracks: List[TrackedObject]):
        """Accumulates AI vehicle positions to discover the true traffic flow corridor."""
        for track in tracks:
            cx, cy = track.anchor_point
            self.accumulated_x_coords.append(cx)
            self.accumulated_y_coords.append(cy)

    def get_ai_traffic_line(self) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """
        Calculates the optimal pink counting line placement based on AI vehicle trajectory density.
        Positions the line directly through the median path of active vehicle movement.
        """
        if len(self.accumulated_y_coords) >= 3:
            # Position line at the median Y coordinate of active vehicles
            median_y = int(np.median(self.accumulated_y_coords))
            min_x = max(0, int(np.min(self.accumulated_x_coords)) - 40)
            max_x = min(self.width, int(np.max(self.accumulated_x_coords)) + 40)
            
            # Ensure line spans at least 80% of screen width
            min_x = min(min_x, int(self.width * 0.05))
            max_x = max(max_x, int(self.width * 0.95))
        else:
            # Default fallback for initial frames (upper-middle at 25% height)
            median_y = int(self.height * 0.25)
            min_x = int(self.width * 0.05)
            max_x = int(self.width * 0.95)

        return ((min_x, median_y), (max_x, median_y))

    def estimate_restricted_rois(self, frame: np.ndarray) -> List[Tuple[int, int]]:
        """
        Detects genuine green vegetation patches.
        If NO real green patch exists, returns EMPTY list [] (NO fake boxes!).
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # HSV range for green vegetation/grass
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])
        green_mask = cv2.inRange(hsv, lower_green, upper_green)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
        
        contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Only keep SIGNIFICANT green patches (area > 2500 pixels)
        large_contours = [c for c in contours if cv2.contourArea(c) > 2500]
        
        if large_contours:
            largest_c = max(large_contours, key=cv2.contourArea)
            epsilon = 0.03 * cv2.arcLength(largest_c, True)
            approx = cv2.approxPolyDP(largest_c, epsilon, True)
            return [tuple(pt[0]) for pt in approx]
            
        # NO fake box if no real green patch exists!
        return []