import argparse
import time
import cv2
import yaml
import logging
import os
import json
import traceback

from edge_its.logging.logger import setup_logging
from edge_its.config.validator import validate_config, ConfigValidationError
from edge_its.io.video_stream import VideoReader, VideoWriter
from edge_its.preprocessing.frame_ops import resize_frame
from edge_its.runtimes.pytorch_runtime import PyTorchRuntime
from edge_its.runtimes.onnx_runtime import ONNXRuntimeCPU
from edge_its.runtimes.qnn_runtime import QNNRuntime
from edge_its.tracking.tracker import ByteTrackAdapter
from edge_its.analytics.engine import TrafficAnalyticsEngine
from edge_its.analytics.auto_geometry import AITrajectoryGeometryEstimator
from edge_its.visualization.drawing import (
    draw_tracks, draw_analytics, draw_masks, overlay_ai_metrics
)

def load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    validate_config(config)
    return config

def create_runtime(backend: str, conf_thresh: float, iou_thresh: float, config: dict):
    backend = backend.lower()
    if backend == "pytorch":
        r = PyTorchRuntime(conf_threshold=conf_thresh, iou_threshold=iou_thresh)
        model_path = config["model"]["pytorch_path"]
    elif backend == "onnx_cpu":
        r = ONNXRuntimeCPU(conf_threshold=conf_thresh, iou_threshold=iou_thresh)
        model_path = config["model"]["onnx_path"]
    elif backend == "qnn":
        r = QNNRuntime(conf_threshold=conf_thresh, iou_threshold=iou_thresh)
        model_path = config["model"]["onnx_path"]
    else:
        raise ValueError(f"Unsupported backend runtime: {backend}")
    return r, model_path

def main():
    parser = argparse.ArgumentParser(description="Edge-ITS Master Vision & Analytics Platform")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--output", type=str, default="results/videos/full_pipeline.mp4")
    parser.add_argument("--runtime", type=str, choices=["pytorch", "onnx_cpu", "qnn"])
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()

    setup_logging()

    reader = None
    writer = None
    runtime = None

    try:
        config = load_config(args.config)
        backend_choice = args.runtime if args.runtime else config["runtime"]["backend"]
        
        conf_thresh = config["detection"]["confidence_threshold"]
        iou_thresh = config["detection"]["iou_threshold"]
        resize_dim = config["model"]["input_size"]

        if not args.source.isdigit() and not os.path.exists(args.source):
            raise FileNotFoundError(f"Input video source not found: {args.source}")

        # Initialize Runtime
        runtime, model_path = create_runtime(backend_choice, conf_thresh, iou_thresh, config)
        
        if not os.path.exists(model_path) and backend_choice in ["onnx_cpu", "qnn"]:
            logging.info(f"ONNX model missing at {model_path}. Auto-exporting...")
            from tools.export_onnx import main as export_onnx
            export_onnx()
            
        runtime.load(model_path)
        runtime.warmup(2)
        meta = runtime.metadata()
        logging.info(f"Active Runtime: {meta['backend']} | Device: {meta['device']}")

        tracker = ByteTrackAdapter(track_buffer=config["tracking"]["track_buffer"])
        
        # Read First Frame
        reader = VideoReader(args.source)
        ret, test_frame, _ = reader.read()
        if not ret:
            raise RuntimeError("Failed to read first frame from input video source.")
        reader.release()

        test_resized = resize_frame(test_frame, resize_dim)
        out_h, out_w = test_resized.shape[:2]

        # Initialize AI Trajectory Geometry Estimator
        ai_geometry = AITrajectoryGeometryEstimator(test_resized.shape)
        
        # Check for genuine green patch ROIs (returns [] if none)
        roi_pts = ai_geometry.estimate_restricted_rois(test_resized)
        if roi_pts:
            logging.info(f"Detected Genuine Vegetation ROI Polygon: {roi_pts}")
        else:
            logging.info("No vegetation/green patches detected. Skipping ROI rendering.")

        # Initial Counting Line
        line_tuple = ai_geometry.get_ai_traffic_line()
        analytics = TrafficAnalyticsEngine(line_coords=line_tuple, roi_polygon=roi_pts)

        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        writer = VideoWriter(args.output, reader.fps, (out_w, out_h))
        reader = VideoReader(args.source)

        logging.info("Processing video stream with AI Trajectory-Aware Geometry...")
        prev_time = time.time()
        frame_count = 0

        while True:
            ret, frame, frame_id = reader.read()
            if not ret:
                break

            proc_frame = resize_frame(frame, resize_dim)

            # AI Inference
            detections, latency = runtime.infer(proc_frame)
            
            # Target Class Filter
            target_classes = config["detection"].get("target_classes", None)
            if target_classes:
                detections = [d for d in detections if d.class_name in target_classes]

            # Tracking
            tracks = tracker.update(detections)
            
            # Accumulate AI Vehicle Trajectories to dynamically position the counting line
            if config["analytics"].get("auto_geometry", False):
                ai_geometry.update_with_tracks(tracks)
                analytics.line = ai_geometry.get_ai_traffic_line()

            # Process Analytics
            events = analytics.process(tracks)

            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0.0
            prev_time = curr_time

            # Render Overlays
            proc_frame = draw_masks(proc_frame, tracks, alpha=0.3)
            proc_frame = draw_tracks(proc_frame, tracks)
            proc_frame = draw_analytics(proc_frame, analytics, analytics.intruding_ids)
            proc_frame = overlay_ai_metrics(proc_frame, fps, frame_id, latency)

            cv2.putText(proc_frame, f"Runtime: {meta['backend']} ({meta['device']})", 
                        (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 2)

            writer.write(proc_frame)

            if not args.no_display:
                cv2.imshow("Edge-ITS Master Platform", proc_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            frame_count += 1

        logging.info(f"Pipeline finished cleanly. Total frames processed: {frame_count}.")
        logging.info(f"Final Traffic Counts: {analytics.counts}")

        log_output_path = "results/logs/analytics_events.json"
        os.makedirs(os.path.dirname(log_output_path), exist_ok=True)
        with open(log_output_path, "w") as f:
            json.dump(analytics.counts, f, indent=4)

    except KeyboardInterrupt:
        logging.warning("Pipeline interrupted by user.")
    except Exception as e:
        logging.error(f"CRITICAL PIPELINE EXCEPTION: {e}")
        logging.error(traceback.format_exc())
    finally:
        if reader: reader.release()
        if writer: writer.release()
        if runtime: runtime.unload()
        if not args.no_display: cv2.destroyAllWindows()

if __name__ == "__main__":
    main()