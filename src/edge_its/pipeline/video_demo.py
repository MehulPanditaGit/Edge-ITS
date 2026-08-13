import argparse
import time
import cv2
import logging
from edge_its.io.video_stream import VideoReader, VideoWriter
from edge_its.preprocessing.frame_ops import resize_frame, draw_roi, overlay_metrics

def main():
    parser = argparse.ArgumentParser(description="Edge-ITS Phase 2: Video Pipeline Demo")
    parser.add_argument("--source", type=str, required=True, help="Path to input video file")
    parser.add_argument("--output", type=str, default="results/videos/output.mp4", help="Path to save output")
    parser.add_argument("--resize", type=int, default=640, help="Resize target (longest side)")
    parser.add_argument("--skip", type=int, default=1, help="Process every Nth frame")
    args = parser.parse_args()

    reader = VideoReader(args.source)
    
    # Determine output size based on resize parameter (we process one frame to check dimensions)
    ret, test_frame, _ = reader.read()
    if not ret:
        logging.error("Failed to read first frame.")
        return
    
    # Reset reader
    reader.release()
    reader = VideoReader(args.source)
    
    test_resized = resize_frame(test_frame, args.resize)
    out_h, out_w = test_resized.shape[:2]
    
    writer = VideoWriter(args.output, reader.fps / args.skip, (out_w, out_h))
    
    # Example ROI (Polygon in the middle of a 640 frame)
    roi = [(100, out_h), (out_w - 100, out_h), (out_w - 200, out_h // 2), (200, out_h // 2)]

    logging.info("Starting pipeline. Press 'q' to stop.")
    
    prev_time = time.time()
    frames_processed = 0

    while True:
        ret, frame, frame_id = reader.read()
        
        # End of stream or corrupt frame limit
        if not ret:
            break
            
        # Optional frame skipping
        if frame_id % args.skip != 0:
            continue
            
        # 1. Preprocessing
        proc_frame = resize_frame(frame, args.resize)
        proc_frame = draw_roi(proc_frame, roi)
        
        # Calculate FPS
        current_time = time.time()
        fps = 1.0 / (current_time - prev_time)
        prev_time = current_time
        
        # 2. Overlay
        proc_frame = overlay_metrics(proc_frame, fps, frame_id)
        
        # 3. Output
        writer.write(proc_frame)
        cv2.imshow("Edge-ITS Pipeline", proc_frame)
        
        frames_processed += 1
        
        # Graceful shutdown on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            logging.info("Early termination requested by user.")
            break

    logging.info(f"Pipeline finished. Processed {frames_processed} frames.")
    reader.release()
    writer.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()