#!/usr/bin/env python3
"""
Convert PyTorch models to ONNX format for faster inference.

Usage:
    python convert_to_onnx.py
    
    # Convert specific models
    python convert_to_onnx.py --od_cropper Models/CNN/best_od_cropper_epoch90.pt
    python convert_to_onnx.py --heatmap Models/CNN/checkpoint_epoch108.pt
    python convert_to_onnx.py --classifier Models/CNN/best_strip_classifier.pth
    
    # Convert all models
    python convert_to_onnx.py --all
"""
import torch
import torch.onnx
import argparse
import os
from pathlib import Path

# Import model definitions
from Interfaces.od_cropper_pytorch import LightweightBBRegressor
from Interfaces.heatmap_point_predictor_pytorch import EdgeHeatmapRegressor
from Interfaces.strip_classifier_pytorch import ODClassificationCNN


def convert_od_cropper(pt_path: str, output_path: str = None, device='cpu'):
    """Convert OD Cropper PyTorch model to ONNX."""
    if output_path is None:
        output_path = pt_path.rsplit('.', 1)[0] + '.onnx'
    
    print(f"[INFO] Converting OD Cropper: {pt_path} -> {output_path}")
    
    # Load model
    model = LightweightBBRegressor(pretrained=False)
    checkpoint = torch.load(pt_path, map_location=device)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    model = model.to(device)
    
    # Create dummy input (1, 3, 160, 160)
    dummy_input = torch.randn(1, 3, 160, 160).to(device)
    
    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    # Remove external data references (if any) to ensure single-file ONNX
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        # Save without external data
        onnx.save_model(onnx_model, output_path, save_as_external_data=False)
    except ImportError:
        pass  # onnx package not available, skip
    
    print(f"[INFO] ✓ OD Cropper ONNX saved to: {output_path}")
    return output_path


def convert_heatmap_point_predictor(pt_path: str, output_path: str = None, device='cpu'):
    """Convert Heatmap Point Predictor PyTorch model to ONNX."""
    if output_path is None:
        output_path = pt_path.rsplit('.', 1)[0] + '.onnx'
    
    print(f"[INFO] Converting Heatmap Point Predictor: {pt_path} -> {output_path}")
    
    # Load model
    model = EdgeHeatmapRegressor(num_columns=10, img_h=224, img_w=512)
    checkpoint = torch.load(pt_path, map_location=device)
    
    # Handle different checkpoint formats
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    elif 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        model.load_state_dict(state_dict, strict=False)
        print("[WARN] Some keys didn't match, loaded with strict=False")
    
    model.eval()
    model = model.to(device)
    
    # Create dummy input (1, 3, 224, 512)
    dummy_input = torch.randn(1, 3, 224, 512).to(device)
    
    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    # Remove external data references (if any) to ensure single-file ONNX
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        # Save without external data
        onnx.save_model(onnx_model, output_path, save_as_external_data=False)
    except ImportError:
        pass  # onnx package not available, skip
    
    print(f"[INFO] ✓ Heatmap Point Predictor ONNX saved to: {output_path}")
    return output_path


def convert_strip_classifier(pth_path: str, output_path: str = None, device='cpu'):
    """Convert Strip Classifier PyTorch model to ONNX."""
    if output_path is None:
        output_path = pth_path.rsplit('.', 1)[0] + '.onnx'
    
    print(f"[INFO] Converting Strip Classifier: {pth_path} -> {output_path}")
    
    # Load model
    model = ODClassificationCNN(num_classes=1)
    checkpoint = torch.load(pth_path, map_location=device, weights_only=False)
    
    # Handle different checkpoint formats
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        model.load_state_dict(state_dict, strict=False)
        print("[WARN] Some keys didn't match, loaded with strict=False")
    
    model.eval()
    model = model.to(device)
    
    # Create dummy input (1, 3, 224, 224)
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    
    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    # Remove external data references (if any) to ensure single-file ONNX
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        # Save without external data
        onnx.save_model(onnx_model, output_path, save_as_external_data=False)
    except ImportError:
        pass  # onnx package not available, skip
    
    print(f"[INFO] ✓ Strip Classifier ONNX saved to: {output_path}")
    return output_path


def verify_onnx(onnx_path: str):
    """Verify ONNX model can be loaded."""
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(onnx_path)
        print(f"[INFO] ✓ ONNX model verified: {onnx_path}")
        print(f"[INFO]   Input: {session.get_inputs()[0].name}, shape: {session.get_inputs()[0].shape}")
        print(f"[INFO]   Output: {session.get_outputs()[0].name}, shape: {session.get_outputs()[0].shape}")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to verify ONNX model: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Convert PyTorch models to ONNX')
    parser.add_argument('--od_cropper', type=str, 
                       default='Models/CNN/best_od_cropper_epoch90.pt',
                       help='Path to OD Cropper PyTorch model')
    parser.add_argument('--heatmap', type=str,
                       default='Models/CNN/checkpoint_epoch108.pt',
                       help='Path to Heatmap Point Predictor PyTorch model')
    parser.add_argument('--classifier', type=str,
                       default='Models/CNN/best_strip_classifier.pth',
                       help='Path to Strip Classifier PyTorch model')
    parser.add_argument('--all', action='store_true',
                       help='Convert all models')
    parser.add_argument('--device', type=str, default='cpu',
                       choices=['cpu', 'cuda'],
                       help='Device to use for conversion')
    parser.add_argument('--verify', action='store_true',
                       help='Verify ONNX models after conversion')
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        print("[WARN] CUDA requested but not available, using CPU")
        device = torch.device('cpu')
    
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] PyTorch version: {torch.__version__}")
    
    converted = []
    
    if args.all or args.od_cropper:
        if os.path.exists(args.od_cropper):
            try:
                onnx_path = convert_od_cropper(args.od_cropper, device=str(device))
                converted.append(onnx_path)
                if args.verify:
                    verify_onnx(onnx_path)
            except Exception as e:
                print(f"[ERROR] Failed to convert OD Cropper: {e}")
                import traceback
                traceback.print_exc()
        else:
            print(f"[WARN] OD Cropper model not found: {args.od_cropper}")
    
    if args.all or args.heatmap:
        if os.path.exists(args.heatmap):
            try:
                onnx_path = convert_heatmap_point_predictor(args.heatmap, device=str(device))
                converted.append(onnx_path)
                if args.verify:
                    verify_onnx(onnx_path)
            except Exception as e:
                print(f"[ERROR] Failed to convert Heatmap Point Predictor: {e}")
                import traceback
                traceback.print_exc()
        else:
            print(f"[WARN] Heatmap Point Predictor model not found: {args.heatmap}")
    
    if args.all or args.classifier:
        if os.path.exists(args.classifier):
            try:
                onnx_path = convert_strip_classifier(args.classifier, device=str(device))
                converted.append(onnx_path)
                if args.verify:
                    verify_onnx(onnx_path)
            except Exception as e:
                print(f"[ERROR] Failed to convert Strip Classifier: {e}")
                import traceback
                traceback.print_exc()
        else:
            print(f"[WARN] Strip Classifier model not found: {args.classifier}")
    
    if converted:
        print(f"\n[INFO] ✓ Successfully converted {len(converted)} model(s) to ONNX:")
        for path in converted:
            print(f"  - {path}")
        print(f"\n[INFO] To use ONNX models, run the app with --onnx flag:")
        print(f"  python main.py --onnx")
    else:
        print("[WARN] No models were converted")


if __name__ == "__main__":
    main()

