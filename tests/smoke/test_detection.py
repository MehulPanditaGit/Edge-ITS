import unittest
import numpy as np
from edge_its.runtimes.pytorch_runtime import PyTorchRuntime

class TestDetectionRuntime(unittest.TestCase):
    def setUp(self):
        self.runtime = PyTorchRuntime(conf_threshold=0.1)
        # Using yolov8n.pt; Ultralytics will auto-download it to the current dir if missing.
        self.runtime.load("yolov8n.pt") 
        self.runtime.warmup(num_frames=1)

    def test_inference_returns_contracts(self):
        # Create a dummy image (e.g., solid gray block)
        dummy_image = np.ones((640, 640, 3), dtype=np.uint8) * 127
        
        detections, latency = self.runtime.infer(dummy_image)
        
        # We expect a list (could be empty if nothing detected, which is fine)
        self.assertIsInstance(detections, list)
        self.assertIsInstance(latency, float)
        self.assertGreater(latency, 0.0)
        
        # Metadata check
        meta = self.runtime.metadata()
        self.assertEqual(meta["backend"], "PyTorch+Ultralytics")

if __name__ == "__main__":
    unittest.main()