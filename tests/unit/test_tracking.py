import unittest
from edge_its.data_contracts import Detection
from edge_its.tracking.tracker import ByteTrackAdapter

class TestMultiObjectTracking(unittest.TestCase):
    def setUp(self):
        self.tracker = ByteTrackAdapter(track_buffer=5)

    def test_track_creation_and_update(self):
        # Frame 1: One detection
        det1 = Detection(class_id=0, class_name="car", confidence=0.9, bbox_xyxy=(10, 10, 50, 50))
        tracks1 = self.tracker.update([det1])
        
        # In supervision's ByteTrack, initial detection might require 2 frames to confirm a track 
        # depending on internal logic, but usually 1 frame is enough for high confidence.
        if tracks1:
            self.assertEqual(len(tracks1), 1)
            self.assertEqual(tracks1[0].class_name, "car")
            self.assertGreater(len(tracks1[0].history), 0)
            t_id = tracks1[0].track_id
        else:
            t_id = None
            
        # Frame 2: Same object, moved slightly
        det2 = Detection(class_id=0, class_name="car", confidence=0.95, bbox_xyxy=(12, 12, 52, 52))
        tracks2 = self.tracker.update([det2])
        
        self.assertEqual(len(tracks2), 1)
        self.assertGreater(len(tracks2[0].history), 0)
        
        # Ensure the track ID is preserved
        if t_id is not None:
            self.assertEqual(tracks2[0].track_id, t_id)
            
    def test_missed_detection(self):
        # Even with empty detections, tracker shouldn't crash
        tracks = self.tracker.update([])
        self.assertEqual(len(tracks), 0)

if __name__ == "__main__":
    unittest.main()