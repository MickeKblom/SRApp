"""
OD Cropper CNN - Lightweight bounding box regressor for OD detection.
Replaces YOLO for OD detection in the new pipeline.
"""
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
OD_INPUT_SIZE = 160
OD_PADDING_X = 0.0
OD_PADDING_Y = 0.15


class LightweightBBRegressor(nn.Module):
    """Lightweight CNN for bounding box regression."""
    def __init__(self, pretrained=True):
        super().__init__()
        mobilenet = torchvision.models.mobilenet_v2(
            weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.backbone = mobilenet.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(mobilenet.last_channel, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, 4)
        )
    
    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.head(x)
        return x


class ODCropperPyTorch:
    """PyTorch implementation of OD Cropper."""
    
    def __init__(self, model_path: str, device=None):
        """
        Initialize OD Cropper model.
        
        Args:
            model_path: Path to model checkpoint (.pt file)
            device: torch.device or None (auto-detect)
        """
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device
        
        # Load model
        self.model = LightweightBBRegressor(pretrained=False).to(device)
        checkpoint = torch.load(model_path, map_location=device)
        
        # Handle different checkpoint formats
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        elif 'model' in checkpoint:
            self.model.load_state_dict(checkpoint['model'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model.eval()
    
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
        tensor_input = transform(img_pil_small).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            pred_bbox = self.model(tensor_input).cpu().numpy()[0]
        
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

