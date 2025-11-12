"""
ONNX implementation of Heatmap Point Predictor.
"""
import onnxruntime as ort
import numpy as np
import cv2
from typing import Tuple

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
POINT_IMG_W = 512
POINT_IMG_H = 224
NUM_COLS = 10
BAND_PCT = 0.96


def extract_points_from_heatmap(heatmap: np.ndarray, num_columns: int, img_h: int, threshold: float = 0.1) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract edge points from heatmap predictions (numpy version).
    
    Args:
        heatmap: Array of shape [2, num_columns, img_h] (upper and lower heatmaps)
        num_columns: Number of columns
        img_h: Image height
        threshold: Minimum confidence threshold
    
    Returns:
        upper_y, lower_y, upper_conf, lower_conf: Arrays of y-coordinates and confidences
    """
    # Apply sigmoid to get probabilities
    heatmap_prob = 1 / (1 + np.exp(-heatmap))  # Sigmoid
    
    upper_y = np.full(num_columns, np.nan, dtype=np.float32)
    lower_y = np.full(num_columns, np.nan, dtype=np.float32)
    upper_conf = np.zeros(num_columns, dtype=np.float32)
    lower_conf = np.zeros(num_columns, dtype=np.float32)
    
    # Extract points using argmax
    for i in range(num_columns):
        upper_hm = heatmap_prob[0, i, :]
        lower_hm = heatmap_prob[1, i, :]
        
        upper_max_idx = np.argmax(upper_hm)
        lower_max_idx = np.argmax(lower_hm)
        
        upper_max_conf = float(upper_hm[upper_max_idx])
        lower_max_conf = float(lower_hm[lower_max_idx])
        
        upper_conf[i] = upper_max_conf
        lower_conf[i] = lower_max_conf
        
        # Only accept points above threshold
        if upper_max_conf > threshold:
            upper_y[i] = float(upper_max_idx)
        if lower_max_conf > threshold:
            lower_y[i] = float(lower_max_idx)
    
    return upper_y, lower_y, upper_conf, lower_conf


class HeatmapPointPredictorONNX:
    """ONNX implementation of heatmap point predictor."""
    
    def __init__(self, onnx_path: str, device=None, num_columns=10, img_w=512, img_h=224, threshold=0.1):
        """
        Initialize ONNX heatmap point predictor.
        
        Args:
            onnx_path: Path to ONNX model file (.onnx)
            device: Device string ('cuda', 'cpu', etc.) or None (auto-detect)
            num_columns: Number of columns to predict
            img_w: Image width
            img_h: Image height
            threshold: Minimum confidence threshold
        """
        self.num_columns = num_columns
        self.img_w = img_w
        self.img_h = img_h
        self.threshold = threshold
        
        # Setup ONNX Runtime providers
        providers = []
        if device == 'cuda' or device is None:
            if 'CUDAExecutionProvider' in ort.get_available_providers():
                providers.append('CUDAExecutionProvider')
        if 'CPUExecutionProvider' not in providers:
            providers.append('CPUExecutionProvider')
        
        # Create session with optimized settings
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        # Optimize for CPU performance
        if device == 'cpu' or (device is None and 'CUDAExecutionProvider' not in providers):
            # Use all available CPU threads
            import os
            num_threads = int(os.environ.get('OMP_NUM_THREADS', os.cpu_count() or 4))
            sess_options.intra_op_num_threads = num_threads
            sess_options.inter_op_num_threads = 1  # Single inter-op thread for better performance
            sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL  # Sequential is often faster on CPU
        
        # Load ONNX model - handle external data gracefully
        try:
            self.session = ort.InferenceSession(onnx_path, sess_options=sess_options, providers=providers)
        except Exception as e:
            if '.onnx.data' in str(e) or 'external data' in str(e).lower():
                raise RuntimeError(
                    f"ONNX model has external data references. "
                    f"Run 'python fix_onnx_external_data.py' to fix, or delete {onnx_path} and regenerate."
                ) from e
            raise
        
        # Get input/output names
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
        print(f"[INFO] ONNX Heatmap Point Predictor loaded from {onnx_path}")
        print(f"[INFO] Using providers: {self.session.get_providers()}")
    
    def predict(self, image_bgr: np.ndarray, return_confidence=False, return_heatmap=False) -> Tuple:
        """
        Predict edge points from image.
        
        Args:
            image_bgr: Input image in BGR format (numpy array, should be 512x224)
            return_confidence: If True, also return confidence values
            return_heatmap: If True, also return full heatmap distributions
        
        Returns:
            If return_confidence=False and return_heatmap=False: (upper_y, lower_y)
            If return_confidence=True: (upper_y, lower_y, upper_conf, lower_conf)
            If return_heatmap=True: adds (upper_heatmap, lower_heatmap) to return tuple
        """
        # Prepare input
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_rgb = (img_rgb - IMAGENET_MEAN) / IMAGENET_STD
        tensor_input = np.transpose(img_rgb, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
        
        # Run inference
        outputs = self.session.run([self.output_name], {self.input_name: tensor_input})
        heatmaps_pred = outputs[0][0]  # Remove batch dimension
        
        # Apply sigmoid to get probabilities
        heatmaps_prob = 1 / (1 + np.exp(-heatmaps_pred))  # Shape: [2, num_columns, img_h]
        
        # Extract points from heatmaps
        upper_y, lower_y, upper_conf, lower_conf = extract_points_from_heatmap(
            heatmaps_pred, self.num_columns, self.img_h, threshold=self.threshold
        )
        
        result = [upper_y, lower_y]
        if return_confidence:
            result.extend([upper_conf, lower_conf])
        if return_heatmap:
            # Return full heatmaps
            upper_heatmap = heatmaps_prob[0]  # Shape: [num_columns, img_h]
            lower_heatmap = heatmaps_prob[1]  # Shape: [num_columns, img_h]
            result.extend([upper_heatmap, lower_heatmap])
        
        return tuple(result)
    
    def get_column_positions(self) -> list:
        """
        Get x-coordinates for columns.
        
        Returns:
            List of x-coordinates
        """
        from tools.geom import select_columns_from_base
        xs_all = select_columns_from_base(
            self.img_w, base_num=24, use_num=20, band_pct=BAND_PCT, drop_ends=2
        )
        xs = xs_all[::2]  # Take every 2nd column for 10 columns
        return xs

