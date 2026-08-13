import sys
import os
from pathlib import Path

root_dir = Path(__file__).resolve().parents[1]
if str(root_dir) not in sys.path: sys.path.insert(0, str(root_dir))
sys.path.insert(0, str(root_dir / "src"))

from edge_its.io.video_stream import VideoReader
from edge_its.preprocessing.frame_ops import resize_frame
from edge_its.runtimes.pytorch_runtime import PyTorchRuntime
from edge_its.runtimes.onnx_runtime import ONNXRuntimeCPU

def debug_full_video(video_path="sample.mp4", step_interval=10, conf_thresh=0.15):
    if not os.path.exists(video_path):
        print(f"Video file not found: {video_path}")
        return

    reader = VideoReader(video_path)
    
    # Initialize runtimes with lower confidence threshold to catch distant objects
    pt_runtime = PyTorchRuntime(conf_threshold=conf_thresh)
    pt_runtime.load("yolov8n.pt")
    
    onnx_runtime = ONNXRuntimeCPU(conf_threshold=conf_thresh)
    onnx_path = "models/exported/yolov8n.onnx"
    if os.path.exists(onnx_path):
        onnx_runtime.load(onnx_path)

    print("=" * 75)
    print("           EDGE-ITS FULL VIDEO DETECTION SCANNER")
    print("=" * 75)

    frame_id = 0
    frames_with_detections = 0

    while True:
        ret, frame, frame_id = reader.read()
        if not ret:
            break

        # Check every Nth frame
        if frame_id % step_interval != 0:
            continue

        proc_frame = resize_frame(frame, 640)
        
        pt_dets, _ = pt_runtime.infer(proc_frame)
        onnx_dets, _ = onnx_runtime.infer(proc_frame) if os.path.exists(onnx_path) else ([], 0)

        if pt_dets or onnx_dets:
            frames_with_detections += 1
            print(f"\n[Frame {frame_id:3d}]")
            
            if pt_dets:
                pt_summary = ", ".join([f"{d.class_name} ({d.confidence:.2f})" for d in pt_dets])
                print(f"  PyTorch : {pt_summary}")
            else:
                print("  PyTorch : No detections")

            if onnx_dets:
                onnx_summary = ", ".join([f"{d.class_name} ({d.confidence:.2f})" for d in onnx_dets])
                print(f"  ONNX CPU: {onnx_summary}")
            else:
                print("  ONNX CPU: No detections")

    reader.release()
    print("\n" + "=" * 75)
    print(f"Scan complete. Total frames in video: {frame_id}.")
    print(f"Scanned every {step_interval}th frame. Found detections on {frames_with_detections} sampled frames.")
    print("=" * 75)

if __name__ == "__main__":
    debug_full_video()