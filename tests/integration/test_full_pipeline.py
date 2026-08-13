import sys
import unittest
import os
from pathlib import Path

root_dir = Path(__file__).resolve().parents[2]
if str(root_dir) not in sys.path: sys.path.insert(0, str(root_dir))
src_dir = root_dir / "src"
if str(src_dir) not in sys.path: sys.path.insert(0, str(src_dir))

from edge_its.pipeline.main import load_config, create_runtime

class TestFullPipelineIntegration(unittest.TestCase):
    def test_config_loading_and_runtime_factory(self):
        config = load_config("configs/default.yaml")
        self.assertIn("runtime", config)
        self.assertIn("analytics", config)
        
        # Test creating ONNX CPU runtime via factory
        runtime, model_path = create_runtime("onnx_cpu", 0.35, 0.5, config)
        meta = runtime.metadata()
        self.assertEqual(meta["backend"], "ONNXRuntimeCPU")

if __name__ == "__main__":
    unittest.main()