import time
import logging
import torch
from typing import List, Tuple, Any
from ultralytics import YOLO

from edge_its.runtimes.base import InferenceRuntime
from edge_its.data_contracts import Detection

class PyTorchRuntime(InferenceRuntime):
    def __init__(self, conf_threshold: float = 0.35, iou_threshold: float = 0.50):
        self.model = None
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = "cpu"

    def load(self, model_path: str, **kwargs) -> None:
        logging.info(f"Loading PyTorch/Ultralytics model from {model_path} onto {self.device}")
        self.model = YOLO(model_path)
        self.model.to(self.device)
        
    def warmup(self, num_frames: int = 1) -> None:
        if self.model is None:
            raise RuntimeError("Model not loaded.")
        logging.info("Warming up model...")
        dummy_input = torch.zeros((1, 3, 640, 640), device=self.device)
        for _ in range(num_frames):
            _ = self.model(dummy_input, verbose=False)
        logging.info("Warmup complete.")

    def infer(self, frame: Any) -> Tuple[List[Detection], float]:
        start_time = time.perf_counter()
        
        results = self.model(frame, conf=self.conf_threshold, iou=self.iou_threshold, verbose=False)
        
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        
        detections = []
        for result in results:
            boxes = result.boxes
            
            # Check if model outputted masks (segmentation models)
            if result.masks is not None:
                masks_polygons = result.masks.xy  # List of normalized/scaled polygon coordinates
            else:
                masks_polygons = [None] * len(boxes)
                
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = self.model.names[cls_id]
                
                # Assign mask if available
                mask = masks_polygons[i] if i < len(masks_polygons) else None
                
                detections.append(Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    bbox_xyxy=(x1, y1, x2, y2),
                    mask=mask
                ))
                
        return detections, latency_ms

    def unload(self) -> None:
        self.model = None
        
    def metadata(self) -> dict:
        return {
            "backend": "PyTorch+Ultralytics",
            "device": self.device,
            "precision": "fp32"
        }