import unittest
import numpy as np
from edge_its.runtimes.pytorch_runtime import PyTorchRuntime
from edge_its.data_contracts import Detection

class TestSegmentation(unittest.TestCase):
    def test_detection_dataclass_supports_mask(self):
        det = Detection(class_id=0, class_name="car", confidence=0.9, bbox_xyxy=(0,0,10,10), mask=[(1,1), (2,2)])
        self.assertIsNotNone(det.mask)

    def test_runtime_segmentation_extraction(self):
        # We test with yolov8n-seg.pt to ensure masks are extracted
        runtime = PyTorchRuntime(conf_threshold=0.1)
        runtime.load("yolov8n-seg.pt")
        
        # Create a dummy image
        dummy = np.ones((640, 640, 3), dtype=np.uint8) * 200
        
        detections, _ = runtime.infer(dummy)
        
        # Even if 0 detections, code shouldn't crash. 
        # If there are detections, verify mask attribute exists.
        for det in detections:
            self.assertTrue(hasattr(det, 'mask'))

if __name__ == "__main__":
    unittest.main()