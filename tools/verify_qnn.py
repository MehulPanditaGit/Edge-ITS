import os
import logging
import numpy as np
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def create_tiny_onnx_model(filename="models/exported/tiny_model.onnx"):
    """Generates a tiny 1-layer ONNX model (Y = X + 1.0) for NPU validation."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    X = helper.make_tensor_value_info('X', TensorProto.FLOAT, [1, 3, 10, 10])
    Y = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [1, 3, 10, 10])
    
    one = helper.make_tensor('one', TensorProto.FLOAT, [1], [1.0])
    node = helper.make_node('Add', ['X', 'one'], ['Y'])
    
    graph = helper.make_graph([node], 'tiny_graph', [X], [Y], initializer=[one])
    model = helper.make_model(graph, producer_name='edge_its_qnn_verifier')
    onnx.save(model, filename)
    return filename

def main():
    logging.info("=== Edge-ITS Phase 9: Qualcomm QNN / Snapdragon NPU Diagnostic ===")
    
    available = ort.get_available_providers()
    logging.info(f"Registered ONNX Runtime Providers: {available}")
    
    qnn_present = 'QNNExecutionProvider' in available
    logging.info(f"QNNExecutionProvider available in runtime: {qnn_present}")
    
    tiny_model_path = create_tiny_onnx_model()
    
    if qnn_present:
        logging.info("Attempting to bind tiny ONNX model to Qualcomm HTP / NPU...")
        try:
            qnn_options = {'backend_path': 'QnnHtp.dll'}
            session = ort.InferenceSession(
                tiny_model_path, 
                providers=[('QNNExecutionProvider', qnn_options), 'CPUExecutionProvider']
            )
            active = session.get_providers()
            logging.info(f"Session Initialized. Active Providers: {active}")
            
            if 'QNNExecutionProvider' in active:
                logging.info("[SUCCESS] QNNExecutionProvider is ACTIVE on Qualcomm HTP/NPU hardware!")
            else:
                logging.warning("[FALLBACK] Session initialized, but fell back to CPUExecutionProvider.")
                
            dummy_input = np.ones((1, 3, 10, 10), dtype=np.float32)
            outputs = session.run(None, {'X': dummy_input})
            logging.info(f"Tiny model inference successful. Output shape: {outputs[0].shape}")
            
        except Exception as e:
            logging.error(f"QNN Execution Provider failed to load: {e}")
            logging.info("Safely falling back to CPU execution.")
    else:
        logging.warning("QNNExecutionProvider is NOT registered in the standard ONNX Runtime wheel.")
        logging.info("To enable native NPU execution, 'onnxruntime-qnn' or Qualcomm QNN SDK binaries are required.")
        logging.info("System will default gracefully to ONNX CPU Execution Provider.")

if __name__ == "__main__":
    main()