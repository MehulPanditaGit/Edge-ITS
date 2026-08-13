import cv2
import numpy as np
from typing import Tuple, List

def ccw(A: Tuple[float, float], B: Tuple[float, float], C: Tuple[float, float]) -> bool:
    """Helper for segment intersection. Returns True if A, B, C are in counter-clockwise order."""
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])

def intersect(A: Tuple[float, float], B: Tuple[float, float], 
              C: Tuple[float, float], D: Tuple[float, float]) -> bool:
    """Returns True if line segment AB intersects line segment CD."""
    return ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D)

def calculate_direction(A: Tuple[float, float], B: Tuple[float, float], P: Tuple[float, float]) -> float:
    """
    Calculates which side of the line AB the point P is on using the cross product.
    Returns > 0 for one side, < 0 for the other.
    """
    return (B[0] - A[0]) * (P[1] - A[1]) - (B[1] - A[1]) * (P[0] - A[0])

def is_inside_polygon(point: Tuple[float, float], polygon: List[Tuple[int, int]]) -> bool:
    """Returns True if the point is inside the given polygon."""
    if not polygon:
        return False
    pts = np.array(polygon, np.int32)
    # pointPolygonTest returns +1 if inside, 0 if on contour, -1 if outside
    return cv2.pointPolygonTest(pts, point, False) >= 0