#!/usr/bin/env python3
"""
Run complete inference pipeline on validation images with NEW models:
- OD model from All/ (160x160 input, epoch 90)
- Heatmap-based point predictor (10 columns)
- Classifier from All/
"""

import sys
from pathlib import Path
import cv2
import numpy as np
import random
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torchvision import transforms

from typing import Dict, Tuple, List
import time
# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / 'tools'))
from tools import geom

# ===== Configuration =====
OD_INPUT_SIZE = 160  # NEW: 160x160 instead of 80x80
OD_PADDING_X = 0.0
OD_PADDING_Y = 0.15
POINT_IMG_W = 512
POINT_IMG_H = 224
NUM_COLS = 10  # NEW: 10 columns instead of 20
BAND_PCT = 0.96
OUT_H = 224
OUT_W = 512
CLASSIFIER_INPUT_SIZE = 224

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Model paths from Models/CNN folder
MODELS_DIR = project_root / 'Models' / 'CNN'
DEFAULT_OD_MODEL = MODELS_DIR / 'best_od_cropper_epoch90.pt'
DEFAULT_POINT_MODEL = MODELS_DIR / 'checkpoint_epoch108.pt'  # Heatmap model
DEFAULT_CLASSIFIER_MODEL = MODELS_DIR / 'best_strip_classifier.pth'


# ===== Model Definitions =====

class LightweightBBRegressor(nn.Module):
    """Lightweight CNN for bounding box regression."""
    
    def __init__(self, pretrained: bool = True):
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


class EdgeHeatmapRegressor(nn.Module):
    """MobileNetV2-based heatmap predictor - outputs heatmaps instead of direct points."""
    
    def __init__(self, num_columns: int, img_h: int = 224, img_w: int = 512):
        super().__init__()
        m = torchvision.models.mobilenet_v2(
            weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1
        )
        self.backbone = m.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        # Output heatmaps: [2, num_columns, img_h] = 2 * num_columns * img_h values
        self.head = nn.Linear(1280, 2 * num_columns * img_h)
        self.img_h = img_h
        self.num_columns = num_columns
        self.img_w = img_w
    
    def forward(self, x):
        # x: [B, 3, H, W] = [B, 3, 224, 512]
        x = self.backbone(x)  # [B, 1280, H', W']
        x = self.pool(x)  # [B, 1280, 1, 1]
        x = torch.flatten(x, 1)  # [B, 1280]
        x = self.head(x)  # [B, 2 * num_columns * img_h]
        # Reshape to [B, 2, num_columns, img_h]
        x = x.view(x.size(0), 2, self.num_columns, self.img_h)
        return x


class ODClassificationCNN(nn.Module):
    """MobileNetV2-based binary classifier for unwrapped strips."""
    
    def __init__(self, num_classes: int = 1):
        super().__init__()
        mobilenet = torchvision.models.mobilenet_v2(
            weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1
        )
        self.backbone = mobilenet.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(mobilenet.last_channel, num_classes)
        )
    
    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# ===== Helper Functions =====

def norm_to_pixels(cx: float, cy: float, w: float, h: float, img_w: int, img_h: int):
    """Convert normalized bbox to pixel coordinates."""
    x1 = int((cx - w/2) * img_w)
    y1 = int((cy - h/2) * img_h)
    x2 = int((cx + w/2) * img_w)
    y2 = int((cy + h/2) * img_h)
    x1 = max(0, min(x1, img_w - 1))
    y1 = max(0, min(y1, img_h - 1))
    x2 = max(0, min(x2, img_w - 1))
    y2 = max(0, min(y2, img_h - 1))
    return x1, y1, x2, y2


def extract_points_from_heatmap(heatmap: torch.Tensor, num_columns: int, img_h: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract point coordinates from heatmap via argmax.
    
    Args:
        heatmap: [2, num_columns, img_h] heatmap tensor (after sigmoid)
        num_columns: Number of columns
        img_h: Image height
    
    Returns:
        Tuple of (upper_y, lower_y) arrays of shape [num_columns]
    """
    # Apply sigmoid if needed (in case raw logits passed)
    if isinstance(heatmap, torch.Tensor):
        heatmap_prob = torch.sigmoid(heatmap).detach().cpu().numpy()
    else:
        heatmap_prob = heatmap
    
    upper_heatmap = heatmap_prob[0]  # [num_columns, img_h]
    lower_heatmap = heatmap_prob[1]  # [num_columns, img_h]
    
    upper_y = np.full(num_columns, np.nan, dtype=np.float32)
    lower_y = np.full(num_columns, np.nan, dtype=np.float32)
    
    for j in range(num_columns):
        # Upper edge: argmax along height
        upper_col = upper_heatmap[j]
        if upper_col.max() > 0.001:  # Very low threshold - just to avoid pure zeros
            upper_y[j] = float(np.argmax(upper_col))
        
        # Lower edge: argmax along height
        lower_col = lower_heatmap[j]
        if lower_col.max() > 0.001:  # Very low threshold
            lower_y[j] = float(np.argmax(lower_col))
    
    return upper_y, lower_y


def unwrap_with_band_mask(
    img_bgr: np.ndarray,
    xs: list,
    upper_y: np.ndarray,
    lower_y: np.ndarray,
    out_h: int = 224,
    out_w: int = 512
) -> np.ndarray:
    """
    Unwrap image using band_mask method.
    """
    h, w = img_bgr.shape[:2]
    
    # Fit RANSAC circles
    upper_pts = [(float(xs[i]), float(upper_y[i])) for i in range(len(xs)) if not np.isnan(upper_y[i])]
    lower_pts = [(float(xs[i]), float(lower_y[i])) for i in range(len(xs)) if not np.isnan(lower_y[i])]
    
    if len(upper_pts) < 3 or len(lower_pts) < 3:
        raise RuntimeError('Not enough points for RANSAC circle fit')
    
    fu = geom.fit_circle_ransac(upper_pts)
    fl = geom.fit_circle_ransac(lower_pts)
    if fu is None or fl is None:
        raise RuntimeError('RANSAC circle fit failed')
    
    (cux, cuy), ru, _ = fu
    (clx, cly), rl, _ = fl
    
    # Build band_mask
    x_min, x_max = int(min(xs)), int(max(xs))
    yy, xx = np.mgrid[0:h, 0:w]
    du = np.hypot(xx - cux, yy - cuy)
    dl = np.hypot(xx - clx, yy - cly)
    band_x = (xx >= x_min) & (xx <= x_max)
    band_mask = ((dl <= rl) & (du >= ru) & band_x).astype(np.uint8)
    
    # Find columns with band
    cols_with_band = [x for x in range(x_min, x_max + 1) if np.any(band_mask[:, x] > 0)]
    if len(cols_with_band) < 2:
        raise RuntimeError('Band too thin to unwrap')
    
    x_left = min(cols_with_band)
    x_right = max(cols_with_band)
    
    # Create mapping
    xs_real = np.linspace(float(x_left), float(x_right), out_w, dtype=np.float32)
    frac_h = np.linspace(0.0, 1.0, out_h, dtype=np.float32)
    map_x = np.zeros((out_h, out_w), dtype=np.float32)
    map_y = np.zeros((out_h, out_w), dtype=np.float32)
    
    for j, xr in enumerate(xs_real):
        xc = int(round(xr))
        col_idx = np.where(band_mask[:, xc] > 0)[0]
        
        # Handle sparse gaps
        if len(col_idx) == 0:
            found = False
            for dd in range(1, 6):
                for s in (-1, 1):
                    xq = int(np.clip(xc + s * dd, 0, w - 1))
                    tmp = np.where(band_mask[:, xq] > 0)[0]
                    if len(tmp) > 0:
                        col_idx = tmp
                        found = True
                        break
                if found:
                    break
        
        if len(col_idx) == 0:
            y_top, y_bot = 0, h - 1
        else:
            y_top = int(col_idx[0])
            y_bot = int(col_idx[-1])
        
        ys_col = y_top + frac_h * (y_bot - y_top)
        map_x[:, j] = xr
        map_y[:, j] = ys_col
    
    # Remap
    strip = cv2.remap(
        img_bgr, 
        map_x, 
        map_y, 
        interpolation=cv2.INTER_LINEAR, 
        borderMode=cv2.BORDER_REPLICATE
    )
    return strip


# ===== Main Pipeline =====

def load_models(
    od_model_path: str = None,
    point_model_path: str = None,
    classifier_model_path: str = None,
    device: torch.device = None
):
    """Load all models once and return them."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Use default paths if not provided
    if od_model_path is None:
        od_model_path = str(DEFAULT_OD_MODEL)
    if point_model_path is None:
        point_model_path = str(DEFAULT_POINT_MODEL)
    if classifier_model_path is None:
        classifier_model_path = str(DEFAULT_CLASSIFIER_MODEL)
    
    print(f"Loading models on {device}...")
    
    # OD Bounding Box Regressor (160x160)
    od_model = LightweightBBRegressor(pretrained=False).to(device)
    od_checkpoint = torch.load(od_model_path, map_location=device)
    if 'model_state_dict' in od_checkpoint:
        od_model.load_state_dict(od_checkpoint['model_state_dict'])
    elif 'model' in od_checkpoint:
        od_model.load_state_dict(od_checkpoint['model'])
    else:
        od_model.load_state_dict(od_checkpoint)
    od_model.eval()
    print(f"✓ OD model loaded from {od_model_path}")
    
    # Heatmap-based Point Predictor (10 columns)
    point_model = EdgeHeatmapRegressor(num_columns=NUM_COLS, img_h=POINT_IMG_H, img_w=POINT_IMG_W).to(device)
    point_state = torch.load(point_model_path, map_location=device)
    if 'model' in point_state:
        point_model.load_state_dict(point_state['model'])
    elif 'model_state_dict' in point_state:
        point_model.load_state_dict(point_state['model_state_dict'])
    else:
        point_model.load_state_dict(point_state)
    point_model.eval()
    print(f"✓ Heatmap point predictor loaded from {point_model_path}")
    
    # Classifier
    classifier = ODClassificationCNN(num_classes=1).to(device)
    classifier_ckpt = torch.load(classifier_model_path, map_location=device, weights_only=False)
    if 'state_dict' in classifier_ckpt:
        classifier.load_state_dict(classifier_ckpt['state_dict'])
    else:
        classifier.load_state_dict(classifier_ckpt)
    classifier.eval()
    threshold = classifier_ckpt.get('threshold', 0.35)
    print(f"✓ Classifier loaded from {classifier_model_path} (threshold: {threshold:.3f})")
    
    return od_model, point_model, classifier, threshold, device


def process_image(
    img_path: str,
    od_model: nn.Module,
    point_model: nn.Module,
    classifier: nn.Module,
    threshold: float,
    device: torch.device,
    save_intermediate: bool = False,
    output_dir: str = None,
    return_timings: bool = False
) -> Dict:
    """
    Complete pipeline with NEW models (models already loaded):
    - OD Detection (160x160) → Point Prediction (heatmap, 10 cols) → Unwrapping → Classification
    """
    timings = {}
    
    # ===== Step 2: Load and preprocess input image =====
    t0 = time.time()
    img_bgr_orig = cv2.imread(img_path)
    if img_bgr_orig is None:
        raise ValueError(f"Failed to load image: {img_path}")
    timings['load_image'] = time.time() - t0
    
    orig_h, orig_w = img_bgr_orig.shape[:2]
    # Removed print statement to reduce verbosity
    
    # ===== Step 3: Predict OD bounding box (160x160) =====
    t1 = time.time()
    img_small = cv2.resize(img_bgr_orig, (OD_INPUT_SIZE, OD_INPUT_SIZE), interpolation=cv2.INTER_NEAREST)
    img_rgb_small = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)
    img_pil_small = Image.fromarray(img_rgb_small)
    
    transform_od = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    tensor_od = transform_od(img_pil_small).unsqueeze(0).to(device)
    timings['preprocess_od'] = time.time() - t1
    
    t2 = time.time()
    with torch.no_grad():
        pred_bbox = od_model(tensor_od).cpu().numpy()[0]
    timings['od_inference'] = time.time() - t2
    
    # Apply sigmoid to constrain outputs to [0, 1] range (model outputs raw values)
    cx, cy, w, h = 1 / (1 + np.exp(-pred_bbox))  # Sigmoid
    
    # Ensure minimum size
    w = max(w, 0.1)  # At least 10% of image width
    h = max(h, 0.1)  # At least 10% of image height
    
    # Ensure width and height don't exceed image bounds
    w = min(w, 2.0 * min(cx, 1.0 - cx))  # Can't extend beyond image
    h = min(h, 2.0 * min(cy, 1.0 - cy))
    
    x1, y1, x2, y2 = norm_to_pixels(cx, cy, w, h, orig_w, orig_h)
    
    # Ensure valid bbox (x1 < x2, y1 < y2)
    if x1 >= x2:
        x1, x2 = max(0, x2 - 10), min(orig_w, x1 + 10)
    if y1 >= y2:
        y1, y2 = max(0, y2 - 10), min(orig_h, y1 + 10)
    
    # Ensure minimum size
    if x2 - x1 < 10:
        center_x = (x1 + x2) // 2
        x1 = max(0, center_x - 5)
        x2 = min(orig_w, center_x + 5)
    if y2 - y1 < 10:
        center_y = (y1 + y2) // 2
        y1 = max(0, center_y - 5)
        y2 = min(orig_h, center_y + 5)
    
    # Add asymmetric padding (more in Y, none in X)
    bbox_w = x2 - x1
    bbox_h = y2 - y1
    pad_x = int(bbox_w * OD_PADDING_X)
    pad_y = int(bbox_h * OD_PADDING_Y)
    
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(orig_w, x2 + pad_x)
    y2 = min(orig_h, y2 + pad_y)
    
    # Final validation
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    
    # print(f"  Predicted OD bbox: ({x1}, {y1}) to ({x2}, {y2})")  # Commented out
    # print(f"  Bbox size: {x2-x1}x{y2-y1}")  # Commented out
    
    # ===== Step 4: Crop OD region =====
    t3 = time.time()
    if x1 >= x2 or y1 >= y2 or x2 - x1 < 1 or y2 - y1 < 1:
        raise ValueError(f"Invalid bbox coordinates: ({x1}, {y1}) to ({x2}, {y2})")
    
    od_crop = img_bgr_orig[y1:y2, x1:x2]
    if od_crop.size == 0:
        raise ValueError("Empty OD crop!")
    
    crop_h, crop_w = od_crop.shape[:2]
    
    if save_intermediate and output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path / "01_od_crop.jpg"), od_crop)
    
    # ===== Step 5: Resize for point prediction =====
    od_resized = cv2.resize(od_crop, (POINT_IMG_W, POINT_IMG_H), interpolation=cv2.INTER_LINEAR)
    timings['crop_resize'] = time.time() - t3
    
    # ===== Step 6: Predict edge points from heatmaps (10 columns) =====
    t4 = time.time()
    # For 10 columns, select every 2nd point from the 20-column set
    xs_all = geom.select_columns_from_base(
        POINT_IMG_W, base_num=24, use_num=20, band_pct=BAND_PCT, drop_ends=2
    )
    xs = xs_all[::2]  # Take every 2nd column for 10 columns
    
    img_rgb = cv2.cvtColor(od_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img_rgb = (img_rgb - IMAGENET_MEAN) / IMAGENET_STD
    tensor_point = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    timings['preprocess_point'] = time.time() - t4
    
    t5 = time.time()
    with torch.no_grad():
        heatmaps_pred = point_model(tensor_point)  # [1, 2, num_columns, img_h]
        heatmaps_pred = heatmaps_pred.squeeze(0)  # [2, num_columns, img_h]
    timings['point_inference'] = time.time() - t5
    
    t6 = time.time()
    # Extract points from heatmaps
    upper_y, lower_y = extract_points_from_heatmap(heatmaps_pred, NUM_COLS, POINT_IMG_H)
    timings['extract_points'] = time.time() - t6
    
    # ===== Step 7: Map points from resized (512x224) back to original image coordinates =====
    t7 = time.time()
    # Scale factors: from resized (512x224) to crop (crop_w x crop_h)
    scale_x = crop_w / POINT_IMG_W  # crop_w / 512
    scale_y = crop_h / POINT_IMG_H  # crop_h / 224
    
    # Map xs (column positions) from resized to crop coordinates
    xs_crop = [x * scale_x for x in xs]
    
    # Map y coordinates from resized to crop coordinates (preserve NaN values)
    upper_y_crop = upper_y.copy()
    lower_y_crop = lower_y.copy()
    valid_upper = ~np.isnan(upper_y_crop)
    valid_lower = ~np.isnan(lower_y_crop)
    upper_y_crop[valid_upper] = upper_y_crop[valid_upper] * scale_y
    lower_y_crop[valid_lower] = lower_y_crop[valid_lower] * scale_y
    
    # Map from crop coordinates to original image coordinates (add bbox offset)
    xs_orig = [x + x1 for x in xs_crop]
    upper_y_orig = upper_y_crop.copy()
    lower_y_orig = lower_y_crop.copy()
    upper_y_orig[valid_upper] = upper_y_orig[valid_upper] + y1
    lower_y_orig[valid_lower] = lower_y_orig[valid_lower] + y1
    
    timings['map_points'] = time.time() - t7
    
    # ===== Step 8: Fit RANSAC and unwrap from original image =====
    t8 = time.time()
    fu = None
    fl = None
    try:
        # Fit RANSAC circles on original image coordinates
        upper_pts_orig = [(float(xs_orig[i]), float(upper_y_orig[i])) 
                          for i in range(len(xs_orig)) if not np.isnan(upper_y_orig[i])]
        lower_pts_orig = [(float(xs_orig[i]), float(lower_y_orig[i])) 
                          for i in range(len(xs_orig)) if not np.isnan(lower_y_orig[i])]
        
        if len(upper_pts_orig) < 3 or len(lower_pts_orig) < 3:
            raise RuntimeError('Not enough points for RANSAC circle fit')
        
        fu = geom.fit_circle_ransac(upper_pts_orig)
        fl = geom.fit_circle_ransac(lower_pts_orig)
        if fu is None or fl is None:
            raise RuntimeError('RANSAC circle fit failed')
        
        (cux, cuy), ru, _ = fu
        (clx, cly), rl, _ = fl
        
        # Unwrap from original image using mapped points
        unwrapped_strip = unwrap_with_band_mask(
            img_bgr_orig, xs_orig, upper_y_orig, lower_y_orig, OUT_H, OUT_W
        )
        
        if save_intermediate and output_dir:
            cv2.imwrite(str(output_path / "02_unwrapped_strip.jpg"), unwrapped_strip)
    except Exception as e:
        raise RuntimeError(f"Unwrapping failed: {e}")
    timings['unwrapping'] = time.time() - t8
    
    # ===== Step 9: Classify unwrapped strip =====
    t9 = time.time()
    strip_rgb = cv2.cvtColor(unwrapped_strip, cv2.COLOR_BGR2RGB)
    strip_pil = Image.fromarray(strip_rgb)
    
    transform_classifier = transforms.Compose([
        transforms.Resize((CLASSIFIER_INPUT_SIZE, CLASSIFIER_INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    tensor_classifier = transform_classifier(strip_pil).unsqueeze(0).to(device)
    timings['preprocess_classifier'] = time.time() - t9
    
    t10 = time.time()
    with torch.no_grad():
        logit = classifier(tensor_classifier).item()
        prob = 1 / (1 + np.exp(-logit))  # Sigmoid
    timings['classifier_inference'] = time.time() - t10
    
    prediction = "Short" if prob >= threshold else "OK"
    confidence = prob if prob >= threshold else 1 - prob
    
    t11 = time.time()
    # Create visualization with RANSAC circles drawn on original image
    vis_img = img_bgr_orig.copy()
    cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 3)
    
    # Draw RANSAC circles on original image
    if fu is not None and fl is not None:
        (cux, cuy), ru, _ = fu
        (clx, cly), rl, _ = fl
        # Draw circles
        cv2.circle(vis_img, (int(cux), int(cuy)), int(ru), (255, 0, 0), 2)
        cv2.circle(vis_img, (int(clx), int(cly)), int(rl), (0, 0, 255), 2)
        # Draw points
        for i in range(len(xs_orig)):
            if not np.isnan(upper_y_orig[i]):
                cv2.circle(vis_img, (int(xs_orig[i]), int(upper_y_orig[i])), 3, (0, 255, 0), -1)
            if not np.isnan(lower_y_orig[i]):
                cv2.circle(vis_img, (int(xs_orig[i]), int(lower_y_orig[i])), 3, (0, 0, 255), -1)
    
    label_text = f"{prediction} ({prob:.3f})"
    timings['visualization'] = time.time() - t11
    
    timings['total'] = sum(v for k, v in timings.items() if k != 'total')
    cv2.putText(vis_img, label_text, (x1, y1 - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    result = {
        'prediction': prediction,
        'probability': float(prob),
        'confidence': float(confidence),
        'threshold': float(threshold),
        'unwrapped_strip': unwrapped_strip,
        'od_bbox': (x1, y1, x2, y2),
        'od_crop': od_crop,
        'od_resized': od_resized,
        'visualization': vis_img,
        'points_upper': upper_y,  # Points in resized space (for display on resized crop)
        'points_lower': lower_y,   # Points in resized space
        'point_xs': xs,            # Xs in resized space
        'points_upper_orig': upper_y_orig,  # Points mapped to original image
        'points_lower_orig': lower_y_orig,  # Points mapped to original image
        'point_xs_orig': xs_orig            # Xs mapped to original image
    }
    
    if return_timings:
        result['timings'] = timings
    
    return result


def create_visualization(results_list, output_path):
    """Create visualization grid showing all pipeline steps."""
    num_images = len(results_list)
    
    # Steps: 1) Original + bbox, 2) OD crop, 3) OD with points, 4) Unwrapped, 5) Classification
    cols = 5
    rows = num_images
    
    cell_w = 300
    cell_h = 300
    spacing = 10
    label_h = 30
    
    canvas_w = cols * (cell_w + spacing) + spacing
    canvas_h = rows * (cell_h + label_h + spacing) + spacing
    canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255
    
    step_labels = [
        "1. Original + OD BBox",
        "2. OD Crop",
        "3. OD with Points",
        "4. Unwrapped Strip",
        "5. Classification"
    ]
    
    for row_idx, result in enumerate(results_list):
        y_offset = row_idx * (cell_h + label_h + spacing) + spacing
        
        # Step 1: Original image with bounding box
        orig_img = result['visualization'].copy()
        orig_img = cv2.resize(orig_img, (cell_w, cell_h))
        x_offset = spacing
        canvas[y_offset + label_h:y_offset + label_h + cell_h, x_offset:x_offset + cell_w] = orig_img
        cv2.putText(canvas, step_labels[0], (x_offset, y_offset + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        # Step 2: OD crop (maintain aspect ratio)
        od_crop = result['od_crop'].copy()
        crop_h, crop_w = od_crop.shape[:2]
        scale = min(cell_w / crop_w, cell_h / crop_h)
        new_w = int(crop_w * scale)
        new_h = int(crop_h * scale)
        od_crop_resized = cv2.resize(od_crop, (new_w, new_h))
        x_offset = spacing + (cell_w + spacing)
        y_center = y_offset + label_h + cell_h // 2
        x_center = x_offset + cell_w // 2
        y_start = y_center - new_h // 2
        x_start = x_center - new_w // 2
        canvas[y_start:y_start + new_h, x_start:x_start + new_w] = od_crop_resized
        cv2.putText(canvas, step_labels[1], (x_offset, y_offset + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        # Step 3: OD with predicted points
        od_with_points = result['od_resized'].copy()
        od_h, od_w = od_with_points.shape[:2]
        
        # Draw points
        if 'points_upper' in result and 'points_lower' in result and 'point_xs' in result:
            upper_points = result['points_upper']
            lower_points = result['points_lower']
            xs = result['point_xs']
            
            if hasattr(upper_points, '__len__') and len(upper_points) > 0:
                for i, (x, y_upper, y_lower) in enumerate(zip(xs, upper_points, lower_points)):
                    if np.isnan(y_upper) or np.isnan(y_lower):
                        continue
                    x_int = int(round(x))
                    y_upper_int = int(round(y_upper))
                    y_lower_int = int(round(y_lower))
                    
                    if 0 <= x_int < od_w and 0 <= y_upper_int < od_h and 0 <= y_lower_int < od_h:
                        cv2.circle(od_with_points, (x_int, y_upper_int), 4, (0, 255, 0), -1)
                        cv2.circle(od_with_points, (x_int, y_lower_int), 4, (0, 0, 255), -1)
                        cv2.line(od_with_points, (x_int, y_upper_int), (x_int, y_lower_int), (255, 0, 0), 2)
        
        # Resize maintaining aspect ratio
        points_h, points_w = od_with_points.shape[:2]
        scale = min(cell_w / points_w, cell_h / points_h)
        new_w = int(points_w * scale)
        new_h = int(points_h * scale)
        od_with_points_resized = cv2.resize(od_with_points, (new_w, new_h))
        x_offset = spacing + 2 * (cell_w + spacing)
        y_center = y_offset + label_h + cell_h // 2
        x_center = x_offset + cell_w // 2
        y_start = y_center - new_h // 2
        x_start = x_center - new_w // 2
        canvas[y_start:y_start + new_h, x_start:x_start + new_w] = od_with_points_resized
        cv2.putText(canvas, step_labels[2], (x_offset, y_offset + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        # Step 4: Unwrapped strip
        unwrapped = result['unwrapped_strip'].copy()
        unwrapped_h, unwrapped_w = unwrapped.shape[:2]
        scale = min(cell_w / unwrapped_w, cell_h / unwrapped_h)
        new_w = int(unwrapped_w * scale)
        new_h = int(unwrapped_h * scale)
        unwrapped_resized = cv2.resize(unwrapped, (new_w, new_h))
        
        x_offset = spacing + 3 * (cell_w + spacing)
        y_center = y_offset + label_h + cell_h // 2
        x_center = x_offset + cell_w // 2
        y_start = y_center - new_h // 2
        x_start = x_center - new_w // 2
        canvas[y_start:y_start + new_h, x_start:x_start + new_w] = unwrapped_resized
        cv2.putText(canvas, step_labels[3], (x_offset, y_offset + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        # Step 5: Classification result
        pred = result['prediction']
        prob = result['probability']
        color = (0, 255, 0) if pred == 'OK' else (0, 0, 255)
        
        text_img = np.ones((cell_h, cell_w, 3), dtype=np.uint8) * 255
        text = f"{pred}"
        text2 = f"Prob: {prob:.3f}"
        text3 = f"Conf: {result.get('confidence', 0):.3f}"
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.2
        thickness = 2
        
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
        (text_w2, text_h2), _ = cv2.getTextSize(text2, font, 0.7, 1)
        
        x_text = (cell_w - text_w) // 2
        y_text = cell_h // 2 - 20
        x_text2 = (cell_w - text_w2) // 2
        y_text2 = cell_h // 2 + 20
        
        cv2.putText(text_img, text, (x_text, y_text), font, font_scale, color, thickness)
        cv2.putText(text_img, text2, (x_text2, y_text2), font, 0.7, (0, 0, 0), 1)
        cv2.putText(text_img, text3, (x_text2, y_text2 + 25), font, 0.6, (0, 0, 0), 1)
        
        x_offset = spacing + 4 * (cell_w + spacing)
        canvas[y_offset + label_h:y_offset + label_h + cell_h, x_offset:x_offset + cell_w] = text_img
        cv2.putText(canvas, step_labels[4], (x_offset, y_offset + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    cv2.imwrite(str(output_path), canvas)
    print(f"✓ Saved visualization to: {output_path}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run inference pipeline on validation images with NEW models')
    parser.add_argument('--image_dir', type=str, default='Images/CleanedSegm-3-9/train',
                       help='Directory containing images')
    parser.add_argument('--output', type=str, default='validation_pipeline_new_corrected.png',
                       help='Output path for visualization')
    parser.add_argument('--num_images', type=int, default=10,
                       help='Number of images to process')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cuda', 'cpu'],
                       help='Device to use (auto=cuda if available, else cpu)')
    
    args = parser.parse_args()
    
    random.seed(args.seed)
    
    # Find 640x640 images
    print(f"Finding {args.num_images} random 640x640 images in {args.image_dir}...")
    images = []
    # Make path relative to project root if not absolute
    image_dir = Path(args.image_dir) if Path(args.image_dir).is_absolute() else project_root / args.image_dir
    if not image_dir.exists():
        print(f"Error: Image directory does not exist: {image_dir}")
        print(f"Current working directory: {Path.cwd()}")
        sys.exit(1)
    
    # Check both .jpg and .png files
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        for img_path in image_dir.glob(ext):
            try:
                img = cv2.imread(str(img_path))
                if img is not None:
                    h, w = img.shape[:2]
                    if w == 640 and h == 640:
                        images.append(str(img_path))
            except Exception as e:
                print(f"Warning: Could not read {img_path}: {e}")
                pass
    
    if len(images) < args.num_images:
        print(f"Warning: Only found {len(images)} 640x640 images, using all of them")
        selected = images
    else:
        selected = random.sample(images, args.num_images)
    
    print(f"Selected {len(selected)} images:")
    for i, img_path in enumerate(selected, 1):
        print(f"  {i}. {Path(img_path).name}")
    
    # Determine device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    elif args.device == 'cuda':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if not torch.cuda.is_available():
            print("Warning: CUDA not available, falling back to CPU")
    else:
        device = torch.device('cpu')
    
    print(f"\nUsing device: {device}\n")
    
    # Load models ONCE
    load_start = time.time()
    od_model, point_model, classifier, threshold, device = load_models(device=device)
    load_time = time.time() - load_start
    print(f"Model loading time: {load_time:.2f}s\n")
    
    results_list = []
    
    total_time = 0.0
    inference_times = []
    
    for i, img_path in enumerate(selected, 1):
        print(f"Processing Image {i}/{len(selected)}: {Path(img_path).name}...", end=' ', flush=True)
        
        try:
            start_time = time.time()
            result = process_image(
                img_path=img_path,
                od_model=od_model,
                point_model=point_model,
                classifier=classifier,
                threshold=threshold,
                device=device,
                return_timings=True
            )
            elapsed = time.time() - start_time
            inference_times.append(elapsed)
            total_time += elapsed
            results_list.append(result)
            
            # Print detailed timings for first image
            if i == 1 and result.get('timings'):
                timings = result['timings']
                print(f"✓ {result['prediction']} ({elapsed:.3f}s)")
                print(f"  Breakdown: OD={timings.get('od_inference', 0)*1000:.1f}ms, "
                      f"Point={timings.get('point_inference', 0)*1000:.1f}ms, "
                      f"Classify={timings.get('classifier_inference', 0)*1000:.1f}ms, "
                      f"Unwrap={timings.get('unwrapping', 0)*1000:.1f}ms, "
                      f"Other={timings.get('total', 0) - timings.get('od_inference', 0) - timings.get('point_inference', 0) - timings.get('classifier_inference', 0) - timings.get('unwrapping', 0):.3f}s")
            else:
                print(f"✓ {result['prediction']} ({elapsed:.3f}s)")
            
        except Exception as e:
            print(f"✗ Error processing {img_path}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if results_list:
        print(f"\n{'='*60}")
        print(f"Creating visualization for {len(results_list)} images...")
        print(f"{'='*60}\n")
        create_visualization(results_list, args.output)
        print(f"\n✓ Complete! Visualization saved to: {args.output}")
        
        # Print summary
        ok_count = sum(1 for r in results_list if r['prediction'] == 'OK')
        short_count = len(results_list) - ok_count
        print(f"\nSummary:")
        print(f"  OK: {ok_count}/{len(results_list)}")
        print(f"  Short: {short_count}/{len(results_list)}")
        
        if inference_times:
            avg_time = total_time / len(inference_times)
            min_time = min(inference_times)
            max_time = max(inference_times)
            print(f"\nInference Timing:")
            print(f"  Total time: {total_time:.2f}s for {len(inference_times)} images")
            print(f"  Average: {avg_time:.3f}s per image")
            print(f"  Min: {min_time:.3f}s, Max: {max_time:.3f}s")
            print(f"  Throughput: {len(inference_times)/total_time:.2f} images/sec")
            
            # Aggregate timing breakdown
            if results_list and results_list[0].get('timings'):
                all_timings = [r['timings'] for r in results_list if r.get('timings')]
                if all_timings:
                    avg_timings = {}
                    for key in all_timings[0].keys():
                        avg_timings[key] = np.mean([t.get(key, 0) for t in all_timings])
                    
                    print(f"\nDetailed Timing Breakdown (average per image):")
                    print(f"  Load image:        {avg_timings.get('load_image', 0)*1000:.2f}ms")
                    print(f"  Preprocess OD:    {avg_timings.get('preprocess_od', 0)*1000:.2f}ms")
                    print(f"  OD inference:     {avg_timings.get('od_inference', 0)*1000:.2f}ms ({avg_timings.get('od_inference', 0)/avg_time*100:.1f}%)")
                    print(f"  Crop/resize:      {avg_timings.get('crop_resize', 0)*1000:.2f}ms")
                    print(f"  Preprocess point: {avg_timings.get('preprocess_point', 0)*1000:.2f}ms")
                    print(f"  Point inference: {avg_timings.get('point_inference', 0)*1000:.2f}ms ({avg_timings.get('point_inference', 0)/avg_time*100:.1f}%)")
                    print(f"  Extract points:   {avg_timings.get('extract_points', 0)*1000:.2f}ms")
                    print(f"  Unwrapping:       {avg_timings.get('unwrapping', 0)*1000:.2f}ms ({avg_timings.get('unwrapping', 0)/avg_time*100:.1f}%)")
                    print(f"  Preprocess class: {avg_timings.get('preprocess_classifier', 0)*1000:.2f}ms")
                    print(f"  Classify infer:   {avg_timings.get('classifier_inference', 0)*1000:.2f}ms ({avg_timings.get('classifier_inference', 0)/avg_time*100:.1f}%)")
                    print(f"  Visualization:    {avg_timings.get('visualization', 0)*1000:.2f}ms")
                    print(f"  Total:             {avg_timings.get('total', 0)*1000:.2f}ms")
    else:
        print("\n✗ No images processed successfully!")
