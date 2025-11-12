"""
Heatmap-based Point Predictor - Backend-aware wrapper (PyTorch or ONNX).
"""
import os
import torch
from typing import Tuple

# Conditional imports
try:
    from Interfaces.heatmap_point_predictor_onnx import HeatmapPointPredictorONNX
    _ONNX_AVAILABLE = True
except ImportError:
    _ONNX_AVAILABLE = False
    HeatmapPointPredictorONNX = None

from Interfaces.heatmap_point_predictor_pytorch import HeatmapPointPredictorPyTorch, extract_points_from_heatmap

# Re-export extract_points_from_heatmap for compatibility
__all__ = ['HeatmapPointPredictor', 'extract_points_from_heatmap']


class HeatmapPointPredictor:
    """Backend-aware wrapper that selects PyTorch or ONNX based on availability."""
    
    def __init__(self, model_path: str, device=None, num_columns=10, img_w=512, img_h=224, threshold=0.1, onnx_path: str = None, use_onnx: bool = False):
        """
        Initialize heatmap point predictor.
        
        Args:
            model_path: Path to PyTorch checkpoint (.pt file) - required
            device: torch.device or None (auto-detect)
            num_columns: Number of columns to predict
            img_w: Image width
            img_h: Image height
            threshold: Minimum confidence threshold (0.0-1.0) for accepting points
            onnx_path: Path to ONNX model file (.onnx) - optional
            use_onnx: If True, use ONNX if available (else auto-detect)
        """
        self.use_onnx = use_onnx
        self.onnx_path = onnx_path
        self.num_columns = num_columns
        self.img_w = img_w
        self.img_h = img_h
        self._threshold = threshold  # Use private attribute for property
        
        # Determine device string for ONNX
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device
        device_str = 'cuda' if device.type == 'cuda' else 'cpu'
        
        # Try ONNX if requested and available
        if use_onnx and _ONNX_AVAILABLE:
            if onnx_path and os.path.exists(onnx_path):
                self._model = HeatmapPointPredictorONNX(
                    onnx_path, device=device_str, num_columns=num_columns, 
                    img_w=img_w, img_h=img_h, threshold=threshold
                )
                self._backend = "onnx"
                if device_str == 'cpu':
                    print(f"[INFO] Using ONNX backend for Heatmap Point Predictor (CPU mode - may be slower than PyTorch)")
                else:
                    print(f"[INFO] Using ONNX backend for Heatmap Point Predictor")
                return
            elif onnx_path:
                print(f"[WARN] ONNX path provided but file not found: {onnx_path}, falling back to PyTorch")
            else:
                print(f"[WARN] ONNX requested but no onnx_path provided, falling back to PyTorch")
        
        # Fallback to PyTorch
        self._model = HeatmapPointPredictorPyTorch(
            model_path, device=device, num_columns=num_columns, 
            img_w=img_w, img_h=img_h, threshold=threshold
        )
        self._backend = "pytorch"
        print(f"[INFO] Using PyTorch backend for Heatmap Point Predictor")
    
    @property
    def threshold(self):
        """Get the current threshold."""
        return self._threshold
    
    @threshold.setter
    def threshold(self, value):
        """Set threshold and update underlying model."""
        self._threshold = value
        if hasattr(self._model, 'threshold'):
            self._model.threshold = value
            print(f"[INFO] Heatmap threshold set to {value:.3f} on {self._backend} backend")
        else:
            print(f"[WARN] Underlying model does not have threshold attribute")
    
    def predict(self, image_bgr, return_confidence=False, return_heatmap=False) -> Tuple:
        """Predict edge points - delegates to underlying model."""
        return self._model.predict(image_bgr, return_confidence=return_confidence, return_heatmap=return_heatmap)
    
    def get_column_positions(self) -> list:
        """Get column positions - delegates to underlying model."""
        return self._model.get_column_positions()
