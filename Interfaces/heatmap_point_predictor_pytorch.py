"""
Heatmap-based Point Predictor - Predicts edge points using heatmap regression.
Replaces the old point predictor in the new pipeline.
"""
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
from typing import Tuple

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
POINT_IMG_W = 512
POINT_IMG_H = 224
NUM_COLS = 10
BAND_PCT = 0.96


class EdgeHeatmapRegressor(nn.Module):
    """Heatmap-based edge point predictor."""
    def __init__(self, num_columns=10, img_h=224, img_w=512):
        super().__init__()
        mobilenet = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1)
        self.backbone = mobilenet.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.num_columns = num_columns
        self.img_h = img_h
        self.img_w = img_w
        
        # Output: [2, num_columns, img_h] (upper and lower heatmaps)
        self.head = nn.Linear(mobilenet.last_channel, 2 * num_columns * img_h)
    
    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = nn.functional.dropout(x, p=0.2, training=self.training)
        x = self.head(x)
        x = x.view(-1, 2, self.num_columns, self.img_h)
        return x


def extract_points_from_heatmap(heatmap: torch.Tensor, num_columns: int, img_h: int, threshold: float = 0.1) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract edge points from heatmap predictions.
    
    How it works:
    - The model outputs heatmaps of shape [2, num_columns, img_h]
    - For each column, we get a 1D array of img_h (224) values
    - Each value represents the probability/confidence that the edge is at that y-coordinate
    - We find the maximum value (argmax) to get the most likely edge position
    - We only accept points above the threshold to filter out low-confidence predictions
    
    Args:
        heatmap: Tensor of shape [2, num_columns, img_h] (upper and lower heatmaps)
        num_columns: Number of columns
        img_h: Image height (224 pixels)
        threshold: Minimum confidence threshold (0.0-1.0). Points below this are rejected.
    
    Returns:
        upper_y: Array of y-coordinates for upper edge (NaN if below threshold)
        lower_y: Array of y-coordinates for lower edge (NaN if below threshold)
        upper_conf: Array of confidence values for upper edge (0.0-1.0)
        lower_conf: Array of confidence values for lower edge (0.0-1.0)
    """
    # Apply sigmoid to get probabilities (each value is 0.0-1.0)
    heatmap_prob = torch.sigmoid(heatmap)
    
    upper_y = np.full(num_columns, np.nan, dtype=np.float32)
    lower_y = np.full(num_columns, np.nan, dtype=np.float32)
    upper_conf = np.zeros(num_columns, dtype=np.float32)
    lower_conf = np.zeros(num_columns, dtype=np.float32)
    
    # Extract points using argmax
    for i in range(num_columns):
        # Get the heatmap for this column (224 values, one for each y-coordinate)
        upper_hm = heatmap_prob[0, i, :].cpu().numpy()  # Shape: [224]
        lower_hm = heatmap_prob[1, i, :].cpu().numpy()  # Shape: [224]
        
        # Find the y-coordinate with maximum probability
        upper_max_idx = np.argmax(upper_hm)
        lower_max_idx = np.argmax(lower_hm)
        
        # Get the confidence value at that position
        upper_max_conf = float(upper_hm[upper_max_idx])
        lower_max_conf = float(lower_hm[lower_max_idx])
        
        # Store confidence values
        upper_conf[i] = upper_max_conf
        lower_conf[i] = lower_max_conf
        
        # Only accept points above threshold
        if upper_max_conf > threshold:
            upper_y[i] = float(upper_max_idx)
        if lower_max_conf > threshold:
            lower_y[i] = float(lower_max_idx)
    
    return upper_y, lower_y, upper_conf, lower_conf


class HeatmapPointPredictorPyTorch:
    """PyTorch implementation of heatmap point predictor."""
    
    def __init__(self, model_path: str, device=None, num_columns=10, img_w=512, img_h=224, threshold=0.1):
        """
        Initialize heatmap point predictor.
        
        Args:
            model_path: Path to model checkpoint (.pt file)
            device: torch.device or None (auto-detect)
            num_columns: Number of columns to predict
            img_w: Image width
            img_h: Image height
            threshold: Minimum confidence threshold (0.0-1.0) for accepting points
        """
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device
        self.num_columns = num_columns
        self.img_w = img_w
        self.img_h = img_h
        self.threshold = threshold
        
        # Load model
        self.model = EdgeHeatmapRegressor(num_columns=num_columns, img_h=img_h, img_w=img_w).to(device)
        checkpoint = torch.load(model_path, map_location=device)
        
        # Handle different checkpoint formats
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        # Try loading with strict=False to handle mismatched keys
        try:
            self.model.load_state_dict(state_dict, strict=True)
        except RuntimeError:
            self.model.load_state_dict(state_dict, strict=False)
            print("Warning: Some keys in point model checkpoint didn't match. Loaded with strict=False.")
        
        self.model.eval()
    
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
        tensor_input = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            heatmaps_pred = self.model(tensor_input)
            heatmaps_pred = heatmaps_pred.squeeze(0)
        
        # Apply sigmoid to get probabilities
        heatmaps_prob = torch.sigmoid(heatmaps_pred)  # Shape: [2, num_columns, img_h]
        
        # Extract points from heatmaps
        upper_y, lower_y, upper_conf, lower_conf = extract_points_from_heatmap(
            heatmaps_pred, self.num_columns, self.img_h, threshold=self.threshold
        )
        
        result = [upper_y, lower_y]
        if return_confidence:
            result.extend([upper_conf, lower_conf])
        if return_heatmap:
            # Convert to numpy and return full heatmaps
            upper_heatmap = heatmaps_prob[0].cpu().numpy()  # Shape: [num_columns, img_h]
            lower_heatmap = heatmaps_prob[1].cpu().numpy()  # Shape: [num_columns, img_h]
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

