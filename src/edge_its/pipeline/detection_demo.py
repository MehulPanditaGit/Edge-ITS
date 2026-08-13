import argparse
import time
import cv2
import logging
import os

from edge_its.io.video_stream import VideoReader, VideoWriter
from edge_its.preprocessing.frame_ops import resize_frame
from edge_its.runtimes.pytorch_runtime import PyTorchRuntime
from edge_its.visualization.drawing import draw_detections, overlay_ai_metrics

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def main():
    parser = argparse.ArgumentParser(description="Edge-ITS Phase 3: Object Detection Demo")
    parser.add_argument("--source", type=str, required=True, help="Path to input video file")
    parser.add_argument("--output", type=str, default="results/videos/detection_output.mp4")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Path/name of Ultralytics model")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--resize", type=int, default=640, help="Resize target")
    args = parser.parse_args()

    # Ensure output dir exists
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # 1. Initialize Runtime
    runtime = PyTorchRuntime(conf_threshold=args.conf)
    runtime.load(args.model)
    runtime.warmup(num_frames=2)

    # 2. Initialize Video IO
    reader = VideoReader(args.source)
    ret, test_frame, _ = reader.read()
    if not ret:
        logging.error("Failed to read video.")
        return
    reader.release()
    
    reader = VideoReader(args.source)
    test_resized = resize_frame(test_frame, args.resize)
    out_h, out_w = test_resized.shape[:2]
    
    writer = VideoWriter(args.output, reader.fps, (out_w, out_h))

    logging.info(f"Starting detection pipeline on {args.source}. Press 'q' to quit.")
    
    prev_time = time.time()
    
    while True:
        ret, frame, frame_id = reader.read()
        if not ret:
            break
            
        # 1. Preprocess
        proc_frame = resize_frame(frame, args.resize)
        
        # 2. Infer
        detections, latency = runtime.infer(proc_frame)
        
        # Pipeline FPS (End-to-end)
        current_time = time.time()
        fps = 1.0 / (current_time - prev_time)
        prev_time = current_time
        
        # 3. Visualize
        proc_frame = draw_detections(proc_frame, detections)
        proc_frame = overlay_ai_metrics(proc_frame, fps, frame_id, latency)
        
        # 4. Output
        writer.write(proc_frame)
        cv2.imshow("Edge-ITS Detection", proc_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    reader.release()
    writer.release()
    cv2.destroyAllWindows()
    logging.info("Pipeline closed successfully.")

if __name__ == "__main__":
    main()