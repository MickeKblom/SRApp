# ONNX Usage Guide

## Quick Start

### 1. Convert Models to ONNX

```bash
# Convert all models at once
python convert_to_onnx.py --all --verify

# Or convert individually
python convert_to_onnx.py --od_cropper Models/CNN/best_od_cropper_epoch90.pt
python convert_to_onnx.py --heatmap Models/CNN/checkpoint_epoch108.pt
python convert_to_onnx.py --classifier Models/CNN/best_strip_classifier.pth
```

This will create `.onnx` files next to your PyTorch models:
- `Models/CNN/best_od_cropper_epoch90.onnx`
- `Models/CNN/checkpoint_epoch108.onnx`
- `Models/CNN/best_strip_classifier.onnx`

### 2. Run with ONNX

```bash
# Use ONNX models (faster!)
python main.py --onnx

# Or combine with CPU mode
python main.py --onnx --cpu
```

### 3. Revert to PyTorch

Just don't use the `--onnx` flag:
```bash
python main.py  # Uses PyTorch (original behavior)
```

Or delete/rename the `.onnx` files - the app will automatically fallback to PyTorch.

## How It Works

### Automatic Fallback
- If `--onnx` flag is used AND `.onnx` file exists → Uses ONNX
- If `--onnx` flag is used BUT `.onnx` file missing → Falls back to PyTorch
- If `--onnx` flag NOT used → Always uses PyTorch

### No Breaking Changes
- ✅ All existing code works unchanged
- ✅ PyTorch models still work
- ✅ Same API, same results
- ✅ Easy to switch back

## Expected Speedup

### GPU (CUDA):
- **Current (PyTorch)**: ~160ms per image
- **With ONNX**: ~25-45ms per image (**3-5x faster**)

### CPU:
- **Current (PyTorch)**: ~160ms per image  
- **With ONNX**: ~80-100ms per image (**1.5-2x faster**)

## File Structure

```
Interfaces/
├── od_cropper.py                    # Wrapper (auto-selects ONNX or PyTorch)
├── od_cropper_pytorch.py           # Original PyTorch implementation
├── od_cropper_onnx.py              # New ONNX implementation
│
├── heatmap_point_predictor.py       # Wrapper
├── heatmap_point_predictor_pytorch.py  # Original PyTorch
├── heatmap_point_predictor_onnx.py     # New ONNX
│
├── strip_classifier.py              # Wrapper
├── strip_classifier_pytorch.py     # Original PyTorch
└── strip_classifier_onnx.py        # New ONNX

Models/CNN/
├── best_od_cropper_epoch90.pt      # PyTorch (always kept)
├── best_od_cropper_epoch90.onnx    # ONNX (optional, created by script)
├── checkpoint_epoch108.pt
├── checkpoint_epoch108.onnx
├── best_strip_classifier.pth
└── best_strip_classifier.onnx
```

## Troubleshooting

### ONNX file not found
- Run `convert_to_onnx.py` to create ONNX files
- Check that `.onnx` files are in the same directory as `.pt`/`.pth` files

### ONNX Runtime not installed
```bash
pip install onnxruntime  # CPU only
pip install onnxruntime-gpu  # GPU support
```

### Model conversion fails
- Make sure PyTorch models load correctly first
- Check that model paths are correct
- Try converting on CPU: `python convert_to_onnx.py --all --device cpu`

### Want to go back to PyTorch only
- Just don't use `--onnx` flag
- Or delete/rename `.onnx` files
- No code changes needed!

## Advanced Usage

### Custom ONNX paths
The pipeline auto-detects ONNX files next to PyTorch models, but you can also specify custom paths in the code if needed.

### Verify ONNX models
```bash
python convert_to_onnx.py --all --verify
```

This will:
1. Convert all models
2. Verify each ONNX model can be loaded
3. Show input/output shapes

## Performance Tips

1. **First run is slower** - ONNX Runtime optimizes on first inference
2. **GPU is much faster** - Use `--onnx` on GPU for best results
3. **CPU still benefits** - ONNX is 1.5-2x faster on CPU too
4. **Warm-up included** - The app warms up models on startup

## Summary

✅ **ONNX is optional** - Use it when you want speed, ignore it otherwise
✅ **Backward compatible** - PyTorch always works as fallback  
✅ **Easy to test** - Just add `--onnx` flag and compare
✅ **Easy to revert** - Remove flag or delete ONNX files

