import unittest
from edge_its.analytics.geometry import intersect, is_inside_polygon
from edge_its.analytics.engine import TrafficAnalyticsEngine
from edge_its.data_contracts import TrackedObject

class TestAnalytics(unittest.TestCase):
    def test_line_intersection(self):
        # Line from (0,5) to (10,5)
        L1, L2 = (0, 5), (10, 5)
        # Trajectory crossing the line vertically
        T1, T2 = (5, 0), (5, 10)
        self.assertTrue(intersect(L1, L2, T1, T2))
        
        # Trajectory parallel, not crossing
        T3, T4 = (0, 0), (10, 0)
        self.assertFalse(intersect(L1, L2, T3, T4))

    def test_roi_intrusion(self):
        poly = [(0, 0), (10, 0), (10, 10), (0, 10)]
        self.assertTrue(is_inside_polygon((5, 5), poly))
        self.assertFalse(is_inside_polygon((15, 15), poly))

    def test_engine_counting(self):
        engine = TrafficAnalyticsEngine(line_coords=((0, 5), (10, 5)))
        
        # Mock track crossing the line
        obj = TrackedObject(
            track_id=1, class_id=0, class_name="car", confidence=0.9, 
            bbox_xyxy=(0,0,0,0), center=(5,10), anchor_point=(5, 10), 
            timestamp=1.0, history=[(5, 0), (5, 10)]
        )
        
        events = engine.process([obj])
        self.assertEqual(len(events), 1)
        self.assertEqual(engine.counts["total_crossed"], 1)
        
        # Should not count again if processed with same history
        events2 = engine.process([obj])
        self.assertEqual(len(events2), 0)
        self.assertEqual(engine.counts["total_crossed"], 1)

if __name__ == "__main__":
    unittest.main()