import argparse
import time
import cv2
import logging
import os

from edge_its.io.video_stream import VideoReader, VideoWriter
from edge_its.preprocessing.frame_ops import resize_frame
from edge_its.runtimes.qnn_runtime import QNNRuntime
from edge_its.visualization.drawing import draw_detections, overlay_ai_metrics

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def main():
    parser = argparse.ArgumentParser(description="Edge-ITS Phase 9: Qualcomm QNN NPU Demo")
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--output", type=str, default="results/videos/qnn_output.mp4")
    parser.add_argument("--model", type=str, default="models/exported/yolov8n.onnx")
    parser.add_argument("--resize", type=int, default=640)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Initialize QNN Runtime
    runtime = QNNRuntime(conf_threshold=0.35)
    runtime.load(args.model)
    runtime.warmup(2)
    
    meta = runtime.metadata()
    logging.info(f"Runtime Metadata: {meta}")

    reader = VideoReader(args.source)
    ret, test_frame, _ = reader.read()
    if not ret: return
    test_resized = resize_frame(test_frame, args.resize)
    out_h, out_w = test_resized.shape[:2]
    reader.release()
    
    writer = VideoWriter(args.output, reader.fps, (out_w, out_h))
    reader = VideoReader(args.source)

    logging.info("Starting QNN pipeline. Press 'q' to quit.")
    prev_time = time.time()
    
    while True:
        ret, frame, frame_id = reader.read()
        if not ret: break
            
        proc_frame = resize_frame(frame, args.resize)
        
        # Infer using QNN Runtime
        detections, latency = runtime.infer(proc_frame)
        
        current_time = time.time()
        fps = 1.0 / (current_time - prev_time)
        prev_time = current_time
        
        proc_frame = draw_detections(proc_frame, detections)
        proc_frame = overlay_ai_metrics(proc_frame, fps, frame_id, latency)
        
        # Display backend string on video feed
        backend_str = f"Backend: {meta['backend']}"
        cv2.putText(proc_frame, backend_str, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)
        
        writer.write(proc_frame)
        cv2.imshow("Edge-ITS QNN / NPU Runtime", proc_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    reader.release()
    writer.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()