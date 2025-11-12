from PySide6.QtWidgets import QApplication
import sys
import os
import argparse
from Frontend.main_window import MainWindow

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='SealCheck Application')
    parser.add_argument('--cpu', action='store_true', 
                       help='Force CPU mode (disable GPU/CUDA)')
    parser.add_argument('--onnx', action='store_true',
                       help='Use ONNX models if available (faster inference)')
    parser.add_argument('--overlay', action='store_true',
                       help='Show overlays: RANSAC lines on 512x224 debug image and OD bbox on main frame')
    args = parser.parse_args()
    
    # Set CPU mode if requested
    if args.cpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Hide CUDA devices
        print("[INFO] CPU mode forced via --cpu flag")
    
    # Set ONNX mode if requested
    if args.onnx:
        print("[INFO] ONNX mode enabled via --onnx flag")
        print("[INFO] Will use ONNX models if found, otherwise fallback to PyTorch")
    
    # Set GStreamer plugin path so tcambin can be found
    gst_plugin_path = "/usr/lib/gstreamer-1.0"
    if gst_plugin_path not in os.environ.get("GST_PLUGIN_PATH", ""):
        current_path = os.environ.get("GST_PLUGIN_PATH", "")
        os.environ["GST_PLUGIN_PATH"] = f"{gst_plugin_path}:{current_path}" if current_path else gst_plugin_path
    
    app = QApplication(sys.argv)
    window = MainWindow(force_cpu=args.cpu, use_onnx=args.onnx, show_overlay=args.overlay)
    window.show()
    sys.exit(app.exec())
