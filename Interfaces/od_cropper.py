"""
OD Cropper CNN - Backend-aware wrapper (PyTorch or ONNX).
"""
import os
import torch

# Conditional imports
try:
    from Interfaces.od_cropper_onnx import ODCropperONNX
    _ONNX_AVAILABLE = True
except ImportError:
    _ONNX_AVAILABLE = False
    ODCropperONNX = None

from Interfaces.od_cropper_pytorch import ODCropperPyTorch


class ODCropper:
    """Backend-aware wrapper that selects PyTorch or ONNX based on availability."""
    
    def __init__(self, model_path: str, device=None, onnx_path: str = None, use_onnx: bool = False):
        """
        Initialize OD Cropper model.
        
        Args:
            model_path: Path to PyTorch checkpoint (.pt file) - required
            device: torch.device or None (auto-detect)
            onnx_path: Path to ONNX model file (.onnx) - optional
            use_onnx: If True, use ONNX if available (else auto-detect)
        """
        self.use_onnx = use_onnx
        self.onnx_path = onnx_path
        
        # Determine device string for ONNX
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device
        device_str = 'cuda' if device.type == 'cuda' else 'cpu'
        
        # Try ONNX if requested and available
        if use_onnx and _ONNX_AVAILABLE:
            if onnx_path and os.path.exists(onnx_path):
                self._model = ODCropperONNX(onnx_path, device=device_str)
                self._backend = "onnx"
                if device_str == 'cpu':
                    print(f"[INFO] Using ONNX backend for OD Cropper (CPU mode - may be slower than PyTorch)")
                else:
                    print(f"[INFO] Using ONNX backend for OD Cropper")
                return
            elif onnx_path:
                print(f"[WARN] ONNX path provided but file not found: {onnx_path}, falling back to PyTorch")
            else:
                print(f"[WARN] ONNX requested but no onnx_path provided, falling back to PyTorch")
        
        # Fallback to PyTorch
        self._model = ODCropperPyTorch(model_path, device=device)
        self._backend = "pytorch"
        print(f"[INFO] Using PyTorch backend for OD Cropper")
    
    def predict_bbox(self, image_bgr):
        """Predict OD bounding box - delegates to underlying model."""
        return self._model.predict_bbox(image_bgr)
