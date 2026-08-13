import os
import logging
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def main():
    pt_model_path = "yolov8n.pt"
    export_dir = "models/exported"
    os.makedirs(export_dir, exist_ok=True)
    
    logging.info(f"Loading PyTorch model: {pt_model_path}")
    model = YOLO(pt_model_path)
    
    logging.info("Exporting model to ONNX format (imgsz=640, dynamic=False)...")
    # Export to ONNX
    exported_file = model.export(format="onnx", imgsz=640, dynamic=False, simplify=True)
    
    # Move to models/exported/yolov8n.onnx
    target_file = os.path.join(export_dir, "yolov8n.onnx")
    if os.path.exists(exported_file) and exported_file != target_file:
        if os.path.exists(target_file):
            os.remove(target_file)
        os.rename(exported_file, target_file)
        
    logging.info(f"ONNX Model successfully exported and saved to: {target_file}")

if __name__ == "__main__":
    main()