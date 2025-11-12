"""
Strip Classifier - Binary classifier for OK/Short classification.
Replaces the old CNN classifier in the new pipeline.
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
CLASSIFIER_INPUT_SIZE = 224


class ODClassificationCNN(nn.Module):
    """Binary classifier for OK/Short classification."""
    def __init__(self, num_classes=1):
        super().__init__()
        mobilenet = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1)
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


class StripClassifierPyTorch:
    """PyTorch implementation of strip classifier."""
    
    def __init__(self, model_path: str, device=None, threshold=None):
        """
        Initialize strip classifier.
        
        Args:
            model_path: Path to model checkpoint (.pth file)
            device: torch.device or None (auto-detect)
            threshold: Classification threshold (None = use checkpoint default)
        """
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device
        
        # Load model
        self.classifier = ODClassificationCNN(num_classes=1).to(device)
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        
        # Handle different checkpoint formats
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        
        # Try loading with strict=False to handle mismatched keys
        try:
            self.classifier.load_state_dict(state_dict, strict=True)
        except RuntimeError:
            self.classifier.load_state_dict(state_dict, strict=False)
            print("Warning: Some keys in classifier checkpoint didn't match. Loaded with strict=False.")
        
        self.classifier.eval()
        
        # Get threshold from checkpoint or use default
        self.threshold = threshold if threshold is not None else checkpoint.get('threshold', 0.35)
    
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
        tensor_input = transform(strip_pil).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logit = self.classifier(tensor_input).item()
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

