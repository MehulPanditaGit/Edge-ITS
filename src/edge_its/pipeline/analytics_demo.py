import argparse
import time
import cv2
import logging
import os

from edge_its.io.video_stream import VideoReader, VideoWriter
from edge_its.preprocessing.frame_ops import resize_frame
from edge_its.runtimes.pytorch_runtime import PyTorchRuntime
from edge_its.tracking.tracker import ByteTrackAdapter
from edge_its.analytics.engine import TrafficAnalyticsEngine
from edge_its.visualization.drawing import draw_tracks, overlay_ai_metrics, draw_analytics

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def main():
    parser = argparse.ArgumentParser(description="Edge-ITS Phase 5: Analytics Demo")
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--output", type=str, default="results/videos/analytics_output.mp4")
    parser.add_argument("--model", type=str, default="yolov8n.pt")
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

    # Define Geometry relative to the output frame size
    # Virtual Line in the middle of the frame
    line_coords = ((100, out_h // 2 + 50), (out_w - 100, out_h // 2 + 50))
    # ROI Polygon near the bottom right
    roi_poly = [(out_w - 250, out_h - 150), (out_w - 50, out_h - 150), 
                (out_w - 50, out_h - 50), (out_w - 250, out_h - 50)]

    analytics = TrafficAnalyticsEngine(line_coords=line_coords, roi_polygon=roi_poly)

    logging.info("Starting analytics pipeline. Press 'q' to quit.")
    prev_time = time.time()
    
    while True:
        ret, frame, frame_id = reader.read()
        if not ret: break
            
        proc_frame = resize_frame(frame, args.resize)
        
        # AI Pipeline
        detections, latency = runtime.infer(proc_frame)
        tracks = tracker.update(detections)
        
        # Analytics
        events = analytics.process(tracks)
        for e in events:
            logging.info(f"EVENT: {e}")

        # Metrics
        current_time = time.time()
        fps = 1.0 / (current_time - prev_time)
        prev_time = current_time
        
        # Visualize
        proc_frame = draw_tracks(proc_frame, tracks)
        proc_frame = draw_analytics(proc_frame, analytics, analytics.intruding_ids)
        proc_frame = overlay_ai_metrics(proc_frame, fps, frame_id, latency)
        
        writer.write(proc_frame)
        cv2.imshow("Edge-ITS Analytics", proc_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    reader.release()
    writer.release()
    cv2.destroyAllWindows()
    
    logging.info(f"Final Counts: {analytics.counts}")

if __name__ == "__main__":
    main()