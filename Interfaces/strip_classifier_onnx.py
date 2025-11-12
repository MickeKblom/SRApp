"""
ONNX implementation of Strip Classifier.
"""
import onnxruntime as ort
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLASSIFIER_INPUT_SIZE = 224


class StripClassifierONNX:
    """ONNX implementation of strip classifier."""
    
    def __init__(self, onnx_path: str, device=None, threshold=0.35):
        """
        Initialize ONNX strip classifier.
        
        Args:
            onnx_path: Path to ONNX model file (.onnx)
            device: Device string ('cuda', 'cpu', etc.) or None (auto-detect)
            threshold: Classification threshold
        """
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
        
        print(f"[INFO] ONNX Strip Classifier loaded from {onnx_path}")
        print(f"[INFO] Using providers: {self.session.get_providers()}")
    
    def predict(self, image_bgr: np.ndarray) -> dict:
        """
        Classify unwrapped strip.
        
        Args:
            image_bgr: Unwrapped strip image in BGR format (numpy array)
        
        Returns:
            Dictionary with:
                - 'prediction': 'OK' or 'Short'
                - 'probability': float (probability of being "Short")
                - 'confidence': float (confidence in prediction)
                - 'class_id': 0 for OK, 1 for Short
        """
        # Prepare input
        strip_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        strip_pil = Image.fromarray(strip_rgb)
        
        transform = transforms.Compose([
            transforms.Resize((CLASSIFIER_INPUT_SIZE, CLASSIFIER_INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        tensor_input = transform(strip_pil).unsqueeze(0).numpy().astype(np.float32)
        
        # Run inference
        outputs = self.session.run([self.output_name], {self.input_name: tensor_input})
        logit = float(outputs[0][0][0])
        prob = 1 / (1 + np.exp(-logit))  # Sigmoid
        
        prediction = "Short" if prob >= self.threshold else "OK"
        confidence = prob if prob >= self.threshold else 1 - prob
        class_id = 1 if prob >= self.threshold else 0
        
        return {
            'prediction': prediction,
            'probability': float(prob),
            'confidence': float(confidence),
            'class_id': class_id,
            'threshold': float(self.threshold)
        }

