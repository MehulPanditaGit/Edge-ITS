import argparse
import time
import cv2
import logging
import os

from edge_its.io.video_stream import VideoReader, VideoWriter
from edge_its.preprocessing.frame_ops import resize_frame
from edge_its.runtimes.pytorch_runtime import PyTorchRuntime
from edge_its.tracking.tracker import ByteTrackAdapter
from edge_its.visualization.drawing import draw_tracks, overlay_ai_metrics, draw_masks

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def main():
    parser = argparse.ArgumentParser(description="Edge-ITS Phase 6: Instance Segmentation")
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--output", type=str, default="results/videos/seg_output.mp4")
    # We use the "-seg" version of the YOLO model!
    parser.add_argument("--model", type=str, default="yolov8n-seg.pt")
    parser.add_argument("--resize", type=int, default=640)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    runtime = PyTorchRuntime(conf_threshold=0.35)
    runtime.load(args.model)
    runtime.warmup(2)
    tracker = ByteTrackAdapter(track_buffer=30)

    reader = VideoReader(args.source)
    ret, test_frame, _ = reader.read()
    if not ret: return
    test_resized = resize_frame(test_frame, args.resize)
    out_h, out_w = test_resized.shape[:2]
    reader.release()
    
    writer = VideoWriter(args.output, reader.fps, (out_w, out_h))
    reader = VideoReader(args.source)

    logging.info("Starting segmentation pipeline. Press 'q' to quit.")
    prev_time = time.time()
    
    while True:
        ret, frame, frame_id = reader.read()
        if not ret: break
            
        proc_frame = resize_frame(frame, args.resize)
        
        # 1. Infer (Segmentation Model)
        detections, latency = runtime.infer(proc_frame)
        
        # 2. Track
        tracks = tracker.update(detections)
        
        current_time = time.time()
        fps = 1.0 / (current_time - prev_time)
        prev_time = current_time
        
        # 3. Visualize (Draw masks FIRST so boxes/IDs draw over them)
        proc_frame = draw_masks(proc_frame, tracks, alpha=0.5)
        proc_frame = draw_tracks(proc_frame, tracks)
        proc_frame = overlay_ai_metrics(proc_frame, fps, frame_id, latency)
        
        writer.write(proc_frame)
        cv2.imshow("Edge-ITS Segmentation", proc_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    reader.release()
    writer.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()