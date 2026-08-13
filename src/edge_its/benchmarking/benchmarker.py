import time
import os
import logging
import numpy as np
from typing import List, Dict, Any

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

from edge_its.io.video_stream import VideoReader
from edge_its.preprocessing.frame_ops import resize_frame
from edge_its.tracking.tracker import ByteTrackAdapter
from edge_its.runtimes.base import InferenceRuntime

class RuntimeBenchmarker:
    def __init__(self, video_source: str, num_frames: int = 150, warmup_frames: int = 10, resize_dim: int = 640):
        self.video_source = video_source
        self.num_frames = num_frames
        self.warmup_frames = warmup_frames
        self.resize_dim = resize_dim

    def benchmark_runtime(self, runtime: InferenceRuntime, model_path: str, tracker_enabled: bool = True) -> Dict[str, Any]:
        logging.info(f"=== Benchmarking Runtime: {runtime.__class__.__name__} ===")
        
        # 1. Model File Size
        model_size_mb = os.path.getsize(model_path) / (1024 * 1024) if os.path.exists(model_path) else 0.0
        
        # 2. Model Load Time
        t0 = time.perf_counter()
        runtime.load(model_path)
        load_time_ms = (time.perf_counter() - t0) * 1000.0
        
        # 3. Warmup Time
        t0 = time.perf_counter()
        runtime.warmup(self.warmup_frames)
        warmup_time_ms = (time.perf_counter() - t0) * 1000.0
        
        # Setup Video IO & Tracker
        reader = VideoReader(self.video_source)
        tracker = ByteTrackAdapter() if tracker_enabled else None
        
        preprocess_times = []
        infer_times = []
        tracking_times = []
        e2e_times = []
        
        process_ref = psutil.Process() if HAS_PSUTIL else None
        peak_mem_mb = 0.0
        
        count = 0
        logging.info(f"Running benchmark loop over {self.num_frames} frames...")
        
        while count < self.num_frames:
            ret, frame, _ = reader.read()
            if not ret:
                # Loop video if shorter than num_frames
                reader.release()
                reader = VideoReader(self.video_source)
                ret, frame, _ = reader.read()
                if not ret: break
                
            frame_start = time.perf_counter()
            
            # Preprocess Stage
            t_prep_0 = time.perf_counter()
            proc_frame = resize_frame(frame, self.resize_dim)
            t_prep = (time.perf_counter() - t_prep_0) * 1000.0
            
            # Infer Stage
            detections, t_infer = runtime.infer(proc_frame)
            
            # Tracking Stage
            t_track_0 = time.perf_counter()
            if tracker:
                _ = tracker.update(detections)
            t_track = (time.perf_counter() - t_track_0) * 1000.0
            
            # End-to-End Latency
            t_e2e = (time.perf_counter() - frame_start) * 1000.0
            
            preprocess_times.append(t_prep)
            infer_times.append(t_infer)
            tracking_times.append(t_track)
            e2e_times.append(t_e2e)
            
            # Memory Check
            if process_ref:
                mem = process_ref.memory_info().rss / (1024 * 1024)
                if mem > peak_mem_mb:
                    peak_mem_mb = mem
                    
            count += 1

        reader.release()
        runtime.unload()
        
        # Statistical Computations
        infer_avg = float(np.mean(infer_times))
        infer_p50 = float(np.percentile(infer_times, 50))
        infer_p95 = float(np.percentile(infer_times, 95))
        e2e_avg = float(np.mean(e2e_times))
        fps = 1000.0 / e2e_avg if e2e_avg > 0 else 0.0
        
        meta = runtime.metadata()
        
        results = {
            "runtime_name": runtime.__class__.__name__,
            "backend": meta.get("backend", "Unknown"),
            "device": meta.get("device", "Unknown"),
            "model_path": model_path,
            "model_size_mb": round(model_size_mb, 2),
            "load_time_ms": round(load_time_ms, 2),
            "warmup_time_ms": round(warmup_time_ms, 2),
            "num_frames_evaluated": count,
            "preprocess_avg_ms": round(float(np.mean(preprocess_times)), 2),
            "infer_avg_ms": round(infer_avg, 2),
            "infer_p50_ms": round(infer_p50, 2),
            "infer_p95_ms": round(infer_p95, 2),
            "tracking_avg_ms": round(float(np.mean(tracking_times)), 2),
            "e2e_avg_ms": round(e2e_avg, 2),
            "fps": round(fps, 1),
            "peak_memory_mb": round(peak_mem_mb, 2)
        }
        
        logging.info(f"Results for {runtime.__class__.__name__}: Infer Avg={infer_avg:.2f}ms | FPS={fps:.1f}")
        return results