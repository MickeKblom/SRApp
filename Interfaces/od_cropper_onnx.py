"""
ONNX implementation of OD Cropper.
"""
import onnxruntime as ort
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
OD_INPUT_SIZE = 160
OD_PADDING_X = 0.0
OD_PADDING_Y = 0.15


class ODCropperONNX:
    """ONNX implementation of OD Cropper."""
    
    def __init__(self, onnx_path: str, device=None):
        """
        Initialize ONNX OD Cropper model.
        
        Args:
            onnx_path: Path to ONNX model file (.onnx)
            device: Device string ('cuda', 'cpu', etc.) or None (auto-detect)
        """
        # Setup ONNX Runtime providers
        providers = []
        if device == 'cuda' or device is None:
            # Try CUDA first if available
            if 'CUDAExecutionProvider' in ort.get_available_providers():
                providers.append('CUDAExecutionProvider')
        # Always add CPU as fallback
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
        
        print(f"[INFO] ONNX OD Cropper loaded from {onnx_path}")
        print(f"[INFO] Using providers: {self.session.get_providers()}")
    
    def predict_bbox(self, image_bgr: np.ndarray) -> tuple:
        """
        Predict OD bounding box from image.
        
        Args:
            image_bgr: Input image in BGR format (numpy array)
        
        Returns:
            (x1, y1, x2, y2) bounding box coordinates in original image space
        """
        orig_h, orig_w = image_bgr.shape[:2]
        
        # Resize to 160x160 for inference
        img_small = cv2.resize(image_bgr, (OD_INPUT_SIZE, OD_INPUT_SIZE), interpolation=cv2.INTER_NEAREST)
        img_rgb_small = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)
        img_pil_small = Image.fromarray(img_rgb_small)
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        tensor_input = transform(img_pil_small).unsqueeze(0).numpy().astype(np.float32)
        
        # Run inference
        outputs = self.session.run([self.output_name], {self.input_name: tensor_input})
        pred_bbox = outputs[0][0]
        
        # Apply sigmoid to constrain outputs to [0, 1] range
        cx, cy, w, h = 1 / (1 + np.exp(-pred_bbox))  # Sigmoid
        
        # Ensure minimum size
        w = max(w, 0.1)
        h = max(h, 0.1)
        
        # Ensure width and height don't exceed image bounds
        w = min(w, 2.0 * min(cx, 1.0 - cx))
        h = min(h, 2.0 * min(cy, 1.0 - cy))
        
        # Convert normalized bbox to pixel coordinates
        x1 = int((cx - w / 2) * orig_w)
        y1 = int((cy - h / 2) * orig_h)
        x2 = int((cx + w / 2) * orig_w)
        y2 = int((cy + h / 2) * orig_h)
        
        # Clamp to image bounds
        x1 = max(0, min(x1, orig_w - 1))
        y1 = max(0, min(y1, orig_h - 1))
        x2 = max(0, min(x2, orig_w - 1))
        y2 = max(0, min(y2, orig_h - 1))
        
        # Ensure valid bbox
        if x1 >= x2:
            x1, x2 = max(0, x2 - 10), min(orig_w, x1 + 10)
        if y1 >= y2:
            y1, y2 = max(0, y2 - 10), min(orig_h, y1 + 10)
        
        if x2 - x1 < 10:
            center_x = (x1 + x2) // 2
            x1 = max(0, center_x - 5)
            x2 = min(orig_w, center_x + 5)
        if y2 - y1 < 10:
            center_y = (y1 + y2) // 2
            y1 = max(0, center_y - 5)
            y2 = min(orig_h, center_y + 5)
        
        # Add asymmetric padding
        bbox_w = x2 - x1
        bbox_h = y2 - y1
        pad_x = int(bbox_w * OD_PADDING_X)
        pad_y = int(bbox_h * OD_PADDING_Y)
        
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(orig_w, x2 + pad_x)
        y2 = min(orig_h, y2 + pad_y)
        
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        
        return (x1, y1, x2, y2)

