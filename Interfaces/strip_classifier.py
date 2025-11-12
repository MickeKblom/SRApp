"""
Strip Classifier - Backend-aware wrapper (PyTorch or ONNX).
"""
import os
import torch

# Conditional imports
try:
    from Interfaces.strip_classifier_onnx import StripClassifierONNX
    _ONNX_AVAILABLE = True
except ImportError:
    _ONNX_AVAILABLE = False
    StripClassifierONNX = None

from Interfaces.strip_classifier_pytorch import StripClassifierPyTorch


class StripClassifier:
    """Backend-aware wrapper that selects PyTorch or ONNX based on availability."""
    
    def __init__(self, model_path: str, device=None, threshold=None, onnx_path: str = None, use_onnx: bool = False):
        """
        Initialize strip classifier.
        
        Args:
            model_path: Path to PyTorch checkpoint (.pth file) - required
            device: torch.device or None (auto-detect)
            threshold: Classification threshold (None = use checkpoint default)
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
                # Get threshold from PyTorch checkpoint if not provided
                if threshold is None:
                    try:
                        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
                        threshold = checkpoint.get('threshold', 0.35)
                    except:
                        threshold = 0.35
                
                self._model = StripClassifierONNX(onnx_path, device=device_str, threshold=threshold)
                self._backend = "onnx"
                self.threshold = threshold
                if device_str == 'cpu':
                    print(f"[INFO] Using ONNX backend for Strip Classifier (CPU mode - may be slower than PyTorch)")
                else:
                    print(f"[INFO] Using ONNX backend for Strip Classifier")
                return
            elif onnx_path:
                print(f"[WARN] ONNX path provided but file not found: {onnx_path}, falling back to PyTorch")
            else:
                print(f"[WARN] ONNX requested but no onnx_path provided, falling back to PyTorch")
        
        # Fallback to PyTorch
        self._model = StripClassifierPyTorch(model_path, device=device, threshold=threshold)
        self._backend = "pytorch"
        self.threshold = self._model.threshold
        print(f"[INFO] Using PyTorch backend for Strip Classifier")
    
    def predict(self, image_bgr):
        """Classify unwrapped strip - delegates to underlying model."""
        return self._model.predict(image_bgr)
