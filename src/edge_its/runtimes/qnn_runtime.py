import logging
import onnxruntime as ort

from edge_its.runtimes.onnx_runtime import ONNXRuntimeCPU

class QNNRuntime(ONNXRuntimeCPU):
    """
    Qualcomm QNN / Snapdragon NPU Runtime Adapter.
    Inherits preprocessing and postprocessing from ONNXRuntimeCPU.
    Attempts to execute on Hexagon HTP / NPU via QNNExecutionProvider.
    """
    def __init__(self, conf_threshold: float = 0.35, iou_threshold: float = 0.50, htp_backend: str = "QnnHtp.dll"):
        super().__init__(conf_threshold, iou_threshold)
        self.htp_backend = htp_backend
        self.is_qnn_active = False
        self.active_provider_name = "CPUExecutionProvider"

    def load(self, model_path: str, **kwargs) -> None:
        logging.info(f"Loading ONNX model for QNN / Snapdragon NPU: {model_path}")
        available = ort.get_available_providers()
        
        providers = []
        if 'QNNExecutionProvider' in available:
            qnn_options = {'backend_path': self.htp_backend}
            providers.append(('QNNExecutionProvider', qnn_options))
        
        # Always append CPU fallback to guarantee system stability
        providers.append('CPUExecutionProvider')
        
        try:
            self.session = ort.InferenceSession(model_path, providers=providers)
            active = self.session.get_providers()
            self.active_provider_name = active[0]
            
            if 'QNNExecutionProvider' in active:
                self.is_qnn_active = True
                logging.info("[SUCCESS] Model bound to QNN Execution Provider (Snapdragon NPU/HTP)!")
            else:
                self.is_qnn_active = False
                logging.warning("[NOTICE] QNN Provider was requested, but runtime selected CPUExecutionProvider.")
                
        except Exception as e:
            logging.error(f"Failed to initialize QNN Session: {e}. Falling back strictly to CPU.")
            self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
            self.active_provider_name = "CPUExecutionProvider"
            self.is_qnn_active = False

        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            self.input_shape = (shape[2], shape[3])

    def metadata(self) -> dict:
        return {
            "backend": "QNNExecutionProvider" if self.is_qnn_active else "CPUExecutionProvider (Fallback)",
            "device": "Snapdragon NPU (HTP)" if self.is_qnn_active else "CPU",
            "npu_accelerated": self.is_qnn_active,
            "precision": "fp16/fp32" if self.is_qnn_active else "fp32"
        }