import unittest
from edge_its.data_contracts import Detection, TrackedObject, FrameResult

class TestDataContracts(unittest.TestCase):
    def test_detection_creation(self):
        det = Detection(
            class_id=0,
            class_name="car",
            confidence=0.95,
            bbox_xyxy=(10.0, 20.0, 100.0, 200.0)
        )
        self.assertEqual(det.class_name, "car")
        self.assertEqual(det.confidence, 0.95)

    def test_frame_result_creation(self):
        frame = FrameResult(frame_id=1, timestamp=1600000.0)
        self.assertEqual(frame.frame_id, 1)
        self.assertEqual(len(frame.detections), 0)

if __name__ == '__main__':
    unittest.main()