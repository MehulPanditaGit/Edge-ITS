import time
import logging
import cv2
import numpy as np
import onnxruntime as ort
from typing import List, Tuple, Any

from edge_its.runtimes.base import InferenceRuntime
from edge_its.data_contracts import Detection

COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
    'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush'
]

class ONNXRuntimeCPU(InferenceRuntime):
    def __init__(self, conf_threshold: float = 0.35, iou_threshold: float = 0.50):
        self.session = None
        self.input_name = None
        self.input_shape = (640, 640)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    def load(self, model_path: str, **kwargs) -> None:
        logging.info(f"Loading ONNX model from {model_path} with CPUExecutionProvider")
        providers = ['CPUExecutionProvider']
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        
        shape = self.session.get_inputs()[0].shape
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            self.input_shape = (shape[2], shape[3])

    def warmup(self, num_frames: int = 1) -> None:
        if self.session is None:
            raise RuntimeError("ONNX Session not loaded.")
        dummy_input = np.zeros((1, 3, self.input_shape[0], self.input_shape[1]), dtype=np.float32)
        for _ in range(num_frames):
            self.session.run(None, {self.input_name: dummy_input})

    def _preprocess(self, frame: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        h, w = frame.shape[:2]
        target_h, target_w = self.input_shape
        
        scale = min(target_w / w, target_h / h)
        nw, nh = int(w * scale), int(h * scale)
        
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        
        canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        canvas[:nh, :nw] = resized
        
        # FIX: Use cv2.cvtColor for safe BGR -> RGB conversion
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        
        # HWC -> CHW, 0.0 - 1.0 normalization
        blob = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)
        
        # FIX: Ensure contiguous memory layout for ONNX Runtime C++ engine
        blob = np.ascontiguousarray(blob)
        return blob, scale, (nw, nh)

    def infer(self, frame: Any) -> Tuple[List[Detection], float]:
        start_time = time.perf_counter()
        
        orig_h, orig_w = frame.shape[:2]
        blob, scale, _ = self._preprocess(frame)
        
        outputs = self.session.run(None, {self.input_name: blob})
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        
        output = np.squeeze(outputs[0], axis=0).T  # Shape: (8400, 84)
        
        boxes = output[:, :4]
        scores = output[:, 4:]
        
        class_ids = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)
        
        mask = confidences >= self.conf_threshold
        boxes = boxes[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]
        
        if len(boxes) == 0:
            return [], latency_ms
            
        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        
        x1 = (cx - w / 2) / scale
        y1 = (cy - h / 2) / scale
        x2 = (cx + w / 2) / scale
        y2 = (cy + h / 2) / scale
        
        boxes_for_nms = []
        for i in range(len(boxes)):
            bx, by = float(x1[i]), float(y1[i])
            bw, bh = float(x2[i] - x1[i]), float(y2[i] - y1[i])
            boxes_for_nms.append([bx, by, bw, bh])
            
        indices = cv2.dnn.NMSBoxes(
            boxes_for_nms, confidences.tolist(), self.conf_threshold, self.iou_threshold
        )
        
        detections = []
        if len(indices) > 0:
            indices = indices.flatten()
            for idx in indices:
                cls_id = int(class_ids[idx])
                cls_name = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else f"class_{cls_id}"
                conf = float(confidences[idx])
                
                bx1 = max(0.0, float(x1[idx]))
                by1 = max(0.0, float(y1[idx]))
                bx2 = min(float(orig_w), float(x2[idx]))
                by2 = min(float(orig_h), float(y2[idx]))
                
                detections.append(Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    bbox_xyxy=(bx1, by1, bx2, by2)
                ))
                
        return detections, latency_ms

    def unload(self) -> None:
        self.session = None

    def metadata(self) -> dict:
        return {
            "backend": "ONNXRuntimeCPU",
            "device": "CPU",
            "precision": "fp32"
        }