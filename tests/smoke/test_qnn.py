import sys
import os
from pathlib import Path

root_dir = Path(__file__).resolve().parents[2]
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import unittest
import numpy as np
from edge_its.runtimes.qnn_runtime import QNNRuntime

class TestQNNRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path = "models/exported/yolov8n.onnx"
        if not os.path.exists(cls.model_path):
            from tools.export_onnx import main as export_onnx
            export_onnx()

    def test_qnn_runtime_initialization_and_fallback(self):
        runtime = QNNRuntime(conf_threshold=0.1)
        # Should initialize gracefully whether QNN is active or falling back to CPU
        runtime.load(self.model_path)
        runtime.warmup(1)
        
        dummy_img = np.ones((640, 640, 3), dtype=np.uint8) * 128
        detections, latency = runtime.infer(dummy_img)
        
        self.assertIsInstance(detections, list)
        self.assertIsInstance(latency, float)
        self.assertGreater(latency, 0.0)
        
        meta = runtime.metadata()
        self.assertIn("backend", meta)
        self.assertIn("npu_accelerated", meta)

if __name__ == "__main__":
    unittest.main()