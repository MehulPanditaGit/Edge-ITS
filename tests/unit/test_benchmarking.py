import sys
import unittest
import os
from pathlib import Path

root_dir = Path(__file__).resolve().parents[2]
if str(root_dir) not in sys.path: sys.path.insert(0, str(root_dir))
src_dir = root_dir / "src"
if str(src_dir) not in sys.path: sys.path.insert(0, str(src_dir))

from edge_its.benchmarking.benchmarker import RuntimeBenchmarker
from edge_its.runtimes.pytorch_runtime import PyTorchRuntime

class TestBenchmarker(unittest.TestCase):
    def test_benchmarker_execution(self):
        # Quick test over 5 frames
        benchmarker = RuntimeBenchmarker(video_source="sample.mp4", num_frames=5, warmup_frames=1)
        runtime = PyTorchRuntime(conf_threshold=0.5)
        
        results = benchmarker.benchmark_runtime(runtime, "yolov8n.pt")
        
        self.assertEqual(results["num_frames_evaluated"], 5)
        self.assertIn("infer_avg_ms", results)
        self.assertGreater(results["fps"], 0.0)

if __name__ == "__main__":
    unittest.main()