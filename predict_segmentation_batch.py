#!/usr/bin/env python3
"""
Batch script to predict segmentation masks on all images in Segmentation/images
and save annotations in COCO format as new_annotations.json
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from shapely.geometry import Polygon
from Interfaces.segm import SegmentationModel
from device_config import DeviceConfig, Backend
import torch

def mask_to_polygons(mask, max_points=200, eps_frac=0.003, min_area_px=25, keep_holes=False):
    """Convert binary mask to polygon contours."""
    m = (mask > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=1)
    mode = cv2.RETR_TREE if keep_holes else cv2.RETR_EXTERNAL
    contours, hierarchy = cv2.findContours(m, mode, cv2.CHAIN_APPROX_NONE)
    polys = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area_px:
            continue
        perim = cv2.arcLength(cnt, True)
        eps = max(1.0, eps_frac * perim)
        approx = cv2.approxPolyDP(cnt, eps, True)
        while len(approx) > max_points:
            eps *= 1.25
            approx = cv2.approxPolyDP(cnt, eps, True)
        poly = approx.reshape(-1, 2).astype(float)
        if len(poly) >= 3:
            polys.append(poly)
    return polys


def process_images_and_generate_annotations():
    """Process all images and generate COCO format annotations."""
    
    # Paths
    images_dir = Path("Images/Saved Images/Segmentation/images")
    output_json_path = Path("Images/Saved Images/Segmentation/new_annotations.json")
    
    if not images_dir.exists():
        print(f"Error: Images directory not found: {images_dir}")
        return
    
    # Initialize segmentation model
    print("Loading segmentation model...")
    device_cfg = DeviceConfig(
        backend=Backend.TORCH,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    segm_model_path = "Models/Segmentation/best.pth"
    if not os.path.exists(segm_model_path):
        print(f"Error: Model not found: {segm_model_path}")
        return
    
    segm_model = SegmentationModel(
        segm_model_path,
        device=device_cfg.device,
        backend=device_cfg.backend
    )
    print(f"Model loaded on device: {device_cfg.device}")
    
    # Initialize COCO JSON structure
    coco_json = {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": 1, "name": "class_1", "supercategory": "none"},
            {"id": 2, "name": "class_2", "supercategory": "none"},
        ],
    }
    
    # Get all image files
    image_files = sorted([f for f in images_dir.iterdir() if f.suffix.lower() in ['.png', '.jpg', '.jpeg']])
    print(f"Found {len(image_files)} images to process")
    
    image_counter = 0
    annotation_counter = 0
    
    # Process each image
    for idx, image_path in enumerate(image_files):
        print(f"\nProcessing [{idx+1}/{len(image_files)}]: {image_path.name}")
        
        try:
            # Load image
            image_bgr = cv2.imread(str(image_path))
            if image_bgr is None:
                print(f"  Warning: Could not load image {image_path.name}")
                continue
            
            h, w = image_bgr.shape[:2]
            
            # Run segmentation
            mask = segm_model.perform_segmentation(image_bgr)
            
            # Convert tensor to numpy if needed
            if hasattr(mask, 'cpu'):
                mask_np = mask.cpu().numpy()
            else:
                mask_np = mask
            
            # Ensure mask is in correct format and normalize class IDs
            if mask_np.dtype != np.uint8:
                if mask_np.max() <= 1.0:
                    mask_np = (mask_np * 255).astype(np.uint8)
                else:
                    mask_np = mask_np.astype(np.uint8)
            
            # Normalize mask: map 255 -> 1, keep 0 -> 0
            # This ensures class_id 1 is used for foreground (instead of 255)
            mask_np = np.where(mask_np > 0, 1, 0).astype(np.uint8)
            
            # Add image metadata
            image_counter += 1
            image_info = {
                "id": image_counter,
                "file_name": image_path.name,
                "width": w,
                "height": h,
            }
            coco_json["images"].append(image_info)
            
            # Process each class in the mask
            unique_classes = np.unique(mask_np)
            print(f"  Found classes: {unique_classes}")
            
            for class_id in unique_classes:
                if class_id == 0:
                    continue  # Skip background
                
                class_mask = (mask_np == class_id).astype(np.uint8)
                polygons = mask_to_polygons(class_mask)
                
                for poly in polygons:
                    # Flatten polygon coordinates [x1, y1, x2, y2, ...]
                    segmentation = poly.ravel().tolist()
                    
                    # Calculate bounding box
                    x_min, y_min = float(np.min(poly[:, 0])), float(np.min(poly[:, 1]))
                    x_max, y_max = float(np.max(poly[:, 0])), float(np.max(poly[:, 1]))
                    bbox = [x_min, y_min, x_max - x_min, y_max - y_min]
                    
                    # Calculate area
                    try:
                        area = float(Polygon(poly).area)
                    except Exception as e:
                        print(f"  Warning: Could not calculate polygon area: {e}")
                        area = float(cv2.contourArea(poly.astype(np.int32)))
                    
                    if len(segmentation) < 6 or area == 0:
                        continue
                    
                    annotation_counter += 1
                    ann = {
                        "id": annotation_counter,
                        "image_id": image_info["id"],
                        "category_id": int(class_id),
                        "segmentation": [segmentation],
                        "bbox": bbox,
                        "area": area,
                        "iscrowd": 0,
                    }
                    coco_json["annotations"].append(ann)
            
            print(f"  Added {len([a for a in coco_json['annotations'] if a['image_id'] == image_counter])} annotations")
            
        except Exception as e:
            print(f"  Error processing {image_path.name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Save annotations JSON
    print(f"\nSaving annotations to {output_json_path}")
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w") as f:
        json.dump(coco_json, f, indent=2)
    
    print(f"\nDone!")
    print(f"  Total images: {len(coco_json['images'])}")
    print(f"  Total annotations: {len(coco_json['annotations'])}")
    print(f"  Saved to: {output_json_path}")


if __name__ == "__main__":
    process_images_and_generate_annotations()

