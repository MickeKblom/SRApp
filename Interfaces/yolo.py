from device_config import Backend
from Interfaces.yolo_original import YOLOModel as YOLOModelTorch
import torch

# Conditional import for TensorRT
try:
    from Interfaces.yolo_trt import YOLOModelTRT
    _TRT_AVAILABLE = True
except ImportError:
    _TRT_AVAILABLE = False
    YOLOModelTRT = None


class YOLOModel:
    """Backend-aware wrapper that selects PyTorch or TensorRT based on backend."""
    def __init__(self, weights_path='best.pt', device: str | torch.device | None = None, backend: Backend = None):
        # Auto-detect backend if not provided
        if backend is None:
            try:
                if torch.cuda.is_available():
                    backend = Backend.TORCH
                else:
                    backend = Backend.TORCH  # Default to PyTorch even on CPU
            except Exception:
                backend = Backend.TORCH
        
        self.backend = backend
        
        # Initialize the appropriate implementation
        if backend == Backend.TRT:
            if not _TRT_AVAILABLE or YOLOModelTRT is None:
                raise ImportError("TensorRT is not available. Install TensorRT or use PyTorch backend.")
            self._model = YOLOModelTRT(
                weights_path=weights_path,
            )
        else:  # TORCH or ORT (ORT not yet implemented, fallback to TORCH)
            self._model = YOLOModelTorch(
                weights_path=weights_path,
                device=device,
            )
    
    # Delegate all calls to the underlying model
    def perform_detection(self, frame, confidence_level=0.25, classes_to_detect=None):
        return self._model.perform_detection(frame, confidence_level, classes_to_detect)
    
    def create_detections_overlay(self, frame, detections):
        return self._model.create_detections_overlay(frame, detections)
