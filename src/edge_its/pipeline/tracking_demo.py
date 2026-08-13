import argparse
import time
import cv2
import logging
import os

from edge_its.io.video_stream import VideoReader, VideoWriter
from edge_its.preprocessing.frame_ops import resize_frame
from edge_its.runtimes.pytorch_runtime import PyTorchRuntime
from edge_its.tracking.tracker import ByteTrackAdapter
from edge_its.visualization.drawing import draw_tracks, overlay_ai_metrics

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def main():
    parser = argparse.ArgumentParser(description="Edge-ITS Phase 4: Tracking Demo")
    parser.add_argument("--source", type=str, required=True, help="Path to input video")
    parser.add_argument("--output", type=str, default="results/videos/tracking_output.mp4")
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--resize", type=int, default=640)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # 1. Initialize Runtime
    runtime = PyTorchRuntime(conf_threshold=0.35)
    runtime.load(args.model)
    runtime.warmup(num_frames=2)

    # 2. Initialize Tracker
    tracker = ByteTrackAdapter(track_buffer=30)

    # 3. Initialize Video IO
    reader = VideoReader(args.source)
    ret, test_frame, _ = reader.read()
    if not ret: return
    reader.release()
    
    reader = VideoReader(args.source)
    test_resized = resize_frame(test_frame, args.resize)
    out_h, out_w = test_resized.shape[:2]
    writer = VideoWriter(args.output, reader.fps, (out_w, out_h))

    logging.info(f"Starting tracking pipeline. Press 'q' to quit.")
    prev_time = time.time()
    
    while True:
        ret, frame, frame_id = reader.read()
        if not ret:
            break
            
        proc_frame = resize_frame(frame, args.resize)
        
        # 1. Detect
        detections, latency = runtime.infer(proc_frame)
        
        # 2. Track
        tracks = tracker.update(detections)
        
        # Pipeline FPS
        current_time = time.time()
        fps = 1.0 / (current_time - prev_time)
        prev_time = current_time
        
        # 3. Visualize
        proc_frame = draw_tracks(proc_frame, tracks)
        proc_frame = overlay_ai_metrics(proc_frame, fps, frame_id, latency)
        
        writer.write(proc_frame)
        cv2.imshow("Edge-ITS Tracking", proc_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    reader.release()
    writer.release()
    cv2.destroyAllWindows()
    logging.info("Pipeline closed successfully.")

if __name__ == "__main__":
    main()