"""
Utility script to clean model checkpoints.
NOTE: This script references old models that no longer exist.
Update the paths if you need to use this script.
"""
import torch
from collections import OrderedDict

# OLD MODEL PATH - no longer exists
# Update this path to point to an actual model if you need to use this script
ckpt_path = "Models/CNN/best.pth"  # This file no longer exists
output_path = "Models/CNN/best2.pth"

print(f"[WARN] This script references old model: {ckpt_path}")
print(f"[WARN] Update the path if you need to use this script.")

# Uncomment and update paths if needed:
# ckpt = torch.load(ckpt_path, map_location="cpu")
# state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
# clean = OrderedDict((k[7:] if k.startswith('module.') else k, v)
#                     for k, v in state_dict.items())
# torch.save(clean, output_path)
