# device_detect.py
from device_config import DeviceConfig, Backend
import os

def auto_device(force_cpu=False) -> DeviceConfig:
    """
    Automatically detect and configure the best device for inference.
    
    Args:
        force_cpu: If True, force CPU mode regardless of GPU availability
    
    Returns:
        DeviceConfig with backend and device settings
    """
    # Force CPU if requested
    if force_cpu:
        print("[INFO] CPU mode forced - using CPU for all models")
        return DeviceConfig(backend=Backend.TORCH, device='cpu')
    
    # Try CUDA first (fastest)
    try:
        import torch
        if torch.cuda.is_available():
            device = DeviceConfig(backend=Backend.TORCH, device='cuda:0', fp16=False)
            print(f"[INFO] CUDA available - using GPU: {torch.cuda.get_device_name(0)}")
            return device
        else:
            print("[INFO] CUDA not available")
    except Exception as e:
        print(f"[INFO] CUDA check failed: {e}")

    # Try ONNX Runtime with preferred GPU providers
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        if 'TensorrtExecutionProvider' in providers:
            print("[INFO] Using TensorRT via ONNX Runtime")
            return DeviceConfig(backend=Backend.ORT, device='TensorrtExecutionProvider')
        if 'CUDAExecutionProvider' in providers:
            print("[INFO] Using CUDA via ONNX Runtime")
            return DeviceConfig(backend=Backend.ORT, device='CUDAExecutionProvider')
        # Windows GPU (AMD/Intel/NVIDIA) via DirectML
        if 'DmlExecutionProvider' in providers:
            print("[INFO] Using DirectML via ONNX Runtime")
            return DeviceConfig(backend=Backend.ORT, device='DmlExecutionProvider')
    except Exception as e:
        print(f"[INFO] ONNX Runtime check failed: {e}")

    # Fallback to CPU
    print("[INFO] Using CPU (no GPU acceleration available)")
    return DeviceConfig(backend=Backend.TORCH, device='cpu')