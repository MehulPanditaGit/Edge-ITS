import sys
import unittest
import numpy as np
from pathlib import Path

root_dir = Path(__file__).resolve().parents[2]
if str(root_dir) not in sys.path: sys.path.insert(0, str(root_dir))
sys.path.insert(0, str(root_dir / "src"))

from edge_its.analytics.auto_geometry import AITrajectoryGeometryEstimator

class TestAutoGeometry(unittest.TestCase):
    def test_ai_trajectory_geometry_estimation(self):
        dummy_frame = np.ones((360, 640, 3), dtype=np.uint8) * 100
        
        estimator = AITrajectoryGeometryEstimator(dummy_frame.shape)
        
        # Test line calculation
        line = estimator.get_ai_traffic_line()
        self.assertEqual(len(line), 2)
        
        # Test green patch detection on plain image (should return empty list [])
        rois = estimator.estimate_restricted_rois(dummy_frame)
        self.assertEqual(len(rois), 0)

if __name__ == "__main__":
    unittest.main()