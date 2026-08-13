import logging

class ConfigValidationError(ValueError):
    pass

def validate_config(config: dict) -> None:
    """Validates the configuration schema and parameter bounds."""
    if "runtime" not in config or "backend" not in config["runtime"]:
        raise ConfigValidationError("Missing 'runtime.backend' in configuration.")
        
    backend = config["runtime"]["backend"].lower()
    valid_backends = ["pytorch", "onnx_cpu", "qnn"]
    if backend not in valid_backends:
        raise ConfigValidationError(f"Invalid runtime backend '{backend}'. Must be one of {valid_backends}.")

    if "detection" not in config:
        raise ConfigValidationError("Missing 'detection' section in configuration.")
        
    conf = config["detection"].get("confidence_threshold", -1.0)
    if not (0.0 <= conf <= 1.0):
        raise ConfigValidationError(f"Invalid confidence_threshold: {conf}. Must be between 0.0 and 1.0.")
        
    iou = config["detection"].get("iou_threshold", -1.0)
    if not (0.0 <= iou <= 1.0):
        raise ConfigValidationError(f"Invalid iou_threshold: {iou}. Must be between 0.0 and 1.0.")

    if "analytics" in config:
        analytics = config["analytics"]
        if analytics.get("enable_line_crossing", False):
            line = analytics.get("line_coords")
            if not line or len(line) != 2:
                raise ConfigValidationError("analytics.line_coords must contain exactly 2 points [[x1,y1], [x2,y2]].")
        if analytics.get("enable_roi_intrusion", False):
            poly = analytics.get("roi_polygon")
            if not poly or len(poly) < 3:
                raise ConfigValidationError("analytics.roi_polygon must contain at least 3 points.")
                
    logging.info("Configuration parameters validated successfully.")