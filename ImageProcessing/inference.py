from Interfaces.yolo import YOLOModel
from Interfaces.od_cropper import ODCropper
from Interfaces.heatmap_point_predictor import HeatmapPointPredictor
from Interfaces.strip_classifier import StripClassifier
from device_config import DeviceConfig, Backend
import torch
import numpy as np
import cv2
from typing import List, Tuple, Optional
import sys
import os
from pathlib import Path
import time

# Import geom from tools directory
try:
    from tools import geom
except ImportError:
    geom = None

class ImageInferencePipeline:
    def __init__(self, 
                 od_cropper_path: str,
                 heatmap_point_predictor_path: str,
                 strip_classifier_path: str,
                 yolo_model_path: str,
                 device_cfg: DeviceConfig,
                 use_onnx: bool = False,
                 od_cropper_onnx_path: str = None,
                 heatmap_point_predictor_onnx_path: str = None,
                 strip_classifier_onnx_path: str = None,
                 show_overlay: bool = False):
        """
        Initialize the new inference pipeline.
        
        Args:
            od_cropper_path: Path to OD cropper model (.pt file)
            heatmap_point_predictor_path: Path to heatmap point predictor model (.pt file)
            strip_classifier_path: Path to strip classifier model (.pth file)
            yolo_model_path: Path to YOLO model (for independent YOLO detection)
            device_cfg: Device configuration
            use_onnx: If True, use ONNX models if available
            od_cropper_onnx_path: Path to OD cropper ONNX model (.onnx) - optional
            heatmap_point_predictor_onnx_path: Path to heatmap point predictor ONNX model (.onnx) - optional
            strip_classifier_onnx_path: Path to strip classifier ONNX model (.onnx) - optional
            show_overlay: If True, draw RANSAC overlays on 512x224 image and OD bbox on main frame
        """
        self.device_cfg = device_cfg
        self.backend = device_cfg.backend
        self.show_overlay = show_overlay
        
        # Initialize models with backend information
        device_str = device_cfg.device if device_cfg.backend == Backend.TORCH else None
        device_torch = torch.device(device_str) if device_str else (
            torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        )
        
        # Auto-detect ONNX paths if not provided but use_onnx is True
        if use_onnx:
            if od_cropper_onnx_path is None:
                # Try to find ONNX file next to PyTorch model
                base_path = od_cropper_path.rsplit('.', 1)[0]
                potential_onnx = f"{base_path}.onnx"
                if os.path.exists(potential_onnx):
                    od_cropper_onnx_path = potential_onnx
            
            if heatmap_point_predictor_onnx_path is None:
                base_path = heatmap_point_predictor_path.rsplit('.', 1)[0]
                potential_onnx = f"{base_path}.onnx"
                if os.path.exists(potential_onnx):
                    heatmap_point_predictor_onnx_path = potential_onnx
            
            if strip_classifier_onnx_path is None:
                base_path = strip_classifier_path.rsplit('.', 1)[0]
                potential_onnx = f"{base_path}.onnx"
                if os.path.exists(potential_onnx):
                    strip_classifier_onnx_path = potential_onnx
        
        # New pipeline models
        print(f"[INFO] Loading OD Cropper on {device_torch}...")
        self.od_cropper = ODCropper(
            od_cropper_path, 
            device=device_torch,
            onnx_path=od_cropper_onnx_path,
            use_onnx=use_onnx
        )
        
        print(f"[INFO] Loading Heatmap Point Predictor on {device_torch}...")
        self.heatmap_point_predictor = HeatmapPointPredictor(
            heatmap_point_predictor_path,
            device=device_torch,
            num_columns=10,
            img_w=512,
            img_h=224,
            onnx_path=heatmap_point_predictor_onnx_path,
            use_onnx=use_onnx
        )
        
        print(f"[INFO] Loading Strip Classifier on {device_torch}...")
        self.strip_classifier = StripClassifier(
            strip_classifier_path, 
            device=device_torch,
            onnx_path=strip_classifier_onnx_path,
            use_onnx=use_onnx
        )
        
        # YOLO model (completely independent, not used in CNN pipeline)
        print("[INFO] Loading YOLO model (independent)...")
        self.yolo_model = YOLOModel(
            yolo_model_path,
            device=device_str,
            backend=self.backend
        )

        if self.backend == Backend.TORCH:
            self.torch = torch
            self.torch_device = device_torch
        elif self.backend == Backend.ORT:
            self._init_onnxruntime(device_cfg)
        elif self.backend == Backend.TRT:
            self._init_tensorrt(device_cfg)
        else:
            raise ValueError("Unknown backend")

    def _init_onnxruntime(self, cfg: DeviceConfig):
        import onnxruntime as ort
        sess_opts = ort.SessionOptions()
        providers = [cfg.device] if cfg.device else ort.get_available_providers()
        self.ort = {"providers": providers}

    def _init_tensorrt(self, cfg: DeviceConfig):
        # TensorRT not yet implemented for new models
        self.trt = {}

    def _unwrap_with_band_mask(
        self, img_bgr: np.ndarray, xs: List[int], upper_y: np.ndarray, 
        lower_y: np.ndarray, out_h: int, out_w: int
    ) -> Tuple[np.ndarray, dict]:
        """
        Unwrap image using band_mask method with RANSAC circles.
        Returns unwrapped strip and RANSAC circle parameters.
        """
        h, w = img_bgr.shape[:2]
        
        # Convert predicted points to list format (filter out NaN values)
        upper_pts = [(float(xs[i]), float(upper_y[i])) for i in range(len(xs)) if not np.isnan(upper_y[i])]
        lower_pts = [(float(xs[i]), float(lower_y[i])) for i in range(len(xs)) if not np.isnan(lower_y[i])]
        
        # Fit RANSAC circles
        if geom is None:
            raise RuntimeError("geom module not available for RANSAC fitting")
        fu = geom.fit_circle_ransac(upper_pts)
        fl = geom.fit_circle_ransac(lower_pts)
        if fu is None or fl is None:
            raise RuntimeError('RANSAC circle fit failed')
        (cux, cuy), ru, _ = fu
        (clx, cly), rl, _ = fl
        
        # Build band_mask: area between two circles (using geom utility)
        x_min, x_max = int(min(xs)), int(max(xs))
        if geom is None:
            raise RuntimeError("geom module not available for building strip mask")
        band_mask = geom.build_strip_mask(
            (h, w), (cux, cuy), ru, (clx, cly), rl, x_min, x_max
        )
        
        # Unwrap exactly the overlayed area using the band mask
        # Optimize: Use vectorized operations instead of Python loop
        cols_with_band = np.where(np.any(band_mask > 0, axis=0))[0]
        if len(cols_with_band) < 2:
            raise RuntimeError('Overlay band too thin or missing to unwrap')
        x_left = int(cols_with_band[0])
        x_right = int(cols_with_band[-1])
        xs_real = np.linspace(float(x_left), float(x_right), out_w, dtype=np.float32)
        frac_h = np.linspace(0.0, 1.0, out_h, dtype=np.float32)
        map_x = np.zeros((out_h, out_w), dtype=np.float32)
        map_y = np.zeros((out_h, out_w), dtype=np.float32)
        
        # Vectorized unwrap: pre-compute column indices
        xc_indices = np.round(xs_real).astype(np.int32)
        xc_indices = np.clip(xc_indices, 0, w - 1)
        
        # For each output column, find the band in the corresponding input column
        for j, xc in enumerate(xc_indices):
            col_mask = band_mask[:, xc]
            col_idx = np.where(col_mask > 0)[0]
            
            if len(col_idx) == 0:
                # if sparse gap, borrow nearest column with band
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
                # fallback hard clamp if still nothing
                y_top, y_bot = 0, h - 1
            else:
                y_top = int(col_idx[0])
                y_bot = int(col_idx[-1])
            
            # Vectorized y mapping
            ys_col = y_top + frac_h * (y_bot - y_top)
            map_x[:, j] = xs_real[j]
            map_y[:, j] = ys_col
        
        # Remap using BORDER_REPLICATE
        strip = cv2.remap(img_bgr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        
        ransac_params = {
            'upper_center': (cux, cuy),
            'upper_radius': ru,
            'lower_center': (clx, cly),
            'lower_radius': rl,
            'band_mask': band_mask,
            'xs': xs,
            'upper_y': upper_y,
            'lower_y': lower_y
        }
        
        return strip, ransac_params
    
    def _create_ransac_overlay_on_resized(
        self, resized_img: np.ndarray, ransac_params: dict
    ) -> np.ndarray:
        """
        Create overlay on 512x224 resized crop showing the exact RANSAC arcs used for unwrapping.
        
        Args:
            resized_img: The 512x224 resized crop image
            ransac_params: Dictionary with RANSAC parameters
            
        Returns:
            Overlay image with RANSAC arcs drawn (exact lines used for unwrapping)
        """
        overlay = resized_img.copy()
        h, w = overlay.shape[:2]
        
        upper_center = ransac_params['upper_center']  # (cux, cuy) in 512x224 space
        lower_center = ransac_params['lower_center']  # (clx, cly) in 512x224 space
        upper_radius = ransac_params['upper_radius']  # ru
        lower_radius = ransac_params['lower_radius']  # rl
        xs = ransac_params.get('xs', [])
        
        # Get x bounds used for unwrapping (same as in build_strip_mask)
        x_min = int(min(xs)) if xs else 0
        x_max = int(max(xs)) if xs else w - 1
        
        # Draw the exact arcs used for unwrapping (within x_min to x_max)
        # These are the edges of the band_mask that define the unwrapping region
        
        # For each x in the range, compute the y coordinates on the circles
        # This matches exactly what build_strip_mask does
        cux, cuy = upper_center[0], upper_center[1]
        clx, cly = lower_center[0], lower_center[1]
        ru = upper_radius
        rl = lower_radius
        
        # Draw the exact edges of the band_mask used for unwrapping
        # Use the band_mask directly to extract the exact boundaries
        band_mask = ransac_params.get('band_mask')
        if band_mask is not None:
            # Extract edges from the actual band_mask used for unwrapping
            upper_arc_points = []
            lower_arc_points = []
            
            for x in range(max(0, x_min), min(w, x_max + 1)):
                col_mask = band_mask[:, x]
                col_idx = np.where(col_mask > 0)[0]
                
                if len(col_idx) > 0:
                    # Upper edge: first row where mask > 0 (y_top)
                    y_top = int(col_idx[0])
                    upper_arc_points.append((x, y_top))
                    
                    # Lower edge: last row where mask > 0 (y_bot)
                    y_bot = int(col_idx[-1])
                    lower_arc_points.append((x, y_bot))
        else:
            # Fallback: compute edges from circles (shouldn't happen if unwrap succeeded)
            upper_arc_points = []
            lower_arc_points = []
            
            for x in range(max(0, x_min), min(w, x_max + 1)):
                # Compute y on upper circle at this x
                dx_u = x - cux
                inside_u = ru * ru - dx_u * dx_u
                if inside_u >= 0:
                    dy_u = np.sqrt(inside_u)
                    y1_u = cuy - dy_u
                    y2_u = cuy + dy_u
                    # Check which is inside lower circle
                    for y_candidate in [y1_u, y2_u]:
                        if 0 <= y_candidate < h:
                            dl_candidate = np.hypot(x - clx, y_candidate - cly)
                            if dl_candidate <= rl:
                                upper_arc_points.append((x, int(y_candidate)))
                                break
                
                # Compute y on lower circle at this x
                dx_l = x - clx
                inside_l = rl * rl - dx_l * dx_l
                if inside_l >= 0:
                    dy_l = np.sqrt(inside_l)
                    y1_l = cly - dy_l
                    y2_l = cly + dy_l
                    # Check which is outside upper circle
                    for y_candidate in [y1_l, y2_l]:
                        if 0 <= y_candidate < h:
                            du_candidate = np.hypot(x - cux, y_candidate - cuy)
                            if du_candidate >= ru:
                                lower_arc_points.append((x, int(y_candidate)))
                                break
        
        # Draw the arcs as connected lines (exact edges used for unwrapping)
        if len(upper_arc_points) > 1:
            pts_upper = np.array(upper_arc_points, dtype=np.int32)
            cv2.polylines(overlay, [pts_upper], False, (0, 255, 0), 3)  # Green, thicker
        
        if len(lower_arc_points) > 1:
            pts_lower = np.array(lower_arc_points, dtype=np.int32)
            cv2.polylines(overlay, [pts_lower], False, (0, 0, 255), 3)  # Red, thicker
        
        # Draw vertical lines at x boundaries
        if x_min >= 0 and x_min < w:
            cv2.line(overlay, (x_min, 0), (x_min, h-1), (255, 255, 0), 2)  # Yellow vertical line
        if x_max >= 0 and x_max < w:
            cv2.line(overlay, (x_max, 0), (x_max, h-1), (255, 255, 0), 2)  # Yellow vertical line
        
        # Draw predicted points for reference
        upper_y = ransac_params.get('upper_y', [])
        lower_y = ransac_params.get('lower_y', [])
        
        for j, x in enumerate(xs):
            if j >= len(upper_y) or j >= len(lower_y):
                continue
            if np.isnan(upper_y[j]) or np.isnan(lower_y[j]):
                continue
            
            x_int = int(x)
            uy_int = int(upper_y[j])
            ly_int = int(lower_y[j])
            
            # Clamp to image bounds
            x_int = max(0, min(w-1, x_int))
            uy_int = max(0, min(h-1, uy_int))
            ly_int = max(0, min(h-1, ly_int))
            
            # Draw upper point (green) - smaller for reference
            cv2.circle(overlay, (x_int, uy_int), 2, (0, 255, 0), -1)
            # Draw lower point (red) - smaller for reference
            cv2.circle(overlay, (x_int, ly_int), 2, (0, 0, 255), -1)
        
        num_points = len([x for j, x in enumerate(xs) if j < len(upper_y) and j < len(lower_y) and not np.isnan(upper_y[j]) and not np.isnan(lower_y[j])])
        print(f"[DEBUG] RANSAC overlay: upper arc from ({cux:.1f}, {cuy:.1f}) radius {ru:.1f}, lower arc from ({clx:.1f}, {cly:.1f}) radius {rl:.1f}")
        print(f"[DEBUG] X bounds: {x_min} to {x_max}, drawn {len(upper_arc_points)} upper arc points, {len(lower_arc_points)} lower arc points, {num_points} predicted points")
        
        return overlay
    
    def _draw_horizontal_bell_curve(
        self, overlay: np.ndarray, x_start: int, y_center: int,
        heatmap_col: np.ndarray, scale_y: float, y_offset: int,
        color: tuple, max_width: int = 25, curve_length: int = 40
    ):
        """
        Draw a fine horizontal bell curve showing confidence distribution along vertical axis.
        The curve extends horizontally from the point, with width representing confidence at each y-position.
        
        Args:
            overlay: Image to draw on
            x_start: X coordinate where curve starts (in main image space)
            y_center: Y coordinate of the predicted point (in main image space)
            heatmap_col: 1D array of shape [img_h] with confidence values (0-1)
            scale_y: Scale factor from resized (224) to crop height
            y_offset: Y offset for crop (y1 from bbox)
            color: BGR color tuple for the curve
            max_width: Maximum width of the bell curve in pixels
            curve_length: Length of the curve extending horizontally from the point
        """
        img_h = len(heatmap_col)
        
        # Build curve points: create a smooth horizontal bell curve
        # The right edge of the curve represents the confidence distribution
        curve_points = []
        
        # Sample y positions (in resized space, then scale to main image)
        # Include all points, but weight by confidence
        for y_idx in range(img_h):
            conf = float(heatmap_col[y_idx])
            
            # Scale y from resized space to main image space
            y_main = int(y_idx * scale_y + y_offset)
            
            if not (0 <= y_main < overlay.shape[0]):
                continue
            
            # The horizontal extent at this y-position is proportional to confidence
            # Higher confidence = curve extends further horizontally
            # Use a minimum threshold to make it more visible
            if conf < 0.01:
                x_end = x_start  # No extension for very low confidence
            else:
                x_end = x_start + int(conf * curve_length)
            
            x_end = max(x_start, min(overlay.shape[1] - 1, x_end))
            
            # Add point for the right edge of the curve
            curve_points.append((x_end, y_main))
        
        # Draw the curve as a smooth fine line connecting the right edge points
        if len(curve_points) > 1:
            # Sort by y to ensure smooth curve (top to bottom)
            curve_points.sort(key=lambda p: p[1])
            
            # Convert to numpy array for polylines
            pts = np.array(curve_points, dtype=np.int32)
            # Draw as a fine line (thickness=1) with anti-aliasing for smoothness
            cv2.polylines(overlay, [pts], False, color, 1, cv2.LINE_AA)
            
            # Draw a vertical line from the point to connect to the curve
            if len(curve_points) > 0:
                # Find the point closest to y_center
                closest_idx = min(range(len(curve_points)), 
                                 key=lambda i: abs(curve_points[i][1] - y_center))
                closest_point = curve_points[closest_idx]
                cv2.line(overlay, (x_start, y_center), (closest_point[0], closest_point[1]), 
                        color, 1, cv2.LINE_AA)
    
    def _create_overlay_with_points_and_ransac(
        self, main_image: np.ndarray, od_bbox: Tuple[int, int, int, int],
        xs_resized: List[int], upper_y: np.ndarray, lower_y: np.ndarray,
        ransac_params: dict, upper_conf: np.ndarray = None, lower_conf: np.ndarray = None,
        upper_heatmap: np.ndarray = None, lower_heatmap: np.ndarray = None
    ) -> np.ndarray:
        """
        Create overlay on main image showing points and curved bounding box.
        Uses the exact same RANSAC circles and band_mask logic as unwrapping.
        Maps coordinates from resized crop (512x224) back to original image coordinates.
        """
        overlay = main_image.copy()
        x1, y1, x2, y2 = od_bbox
        crop_w = x2 - x1
        crop_h = y2 - y1
        
        # Draw OD bounding box if overlay is enabled
        if self.show_overlay:
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 255), 2)  # Magenta rectangle
        
        # Scale factor from resized (512x224) to original crop
        scale_x = crop_w / 512.0
        scale_y = crop_h / 224.0
        
        # Get RANSAC parameters (these are in resized 512x224 space)
        upper_center = ransac_params['upper_center']  # (cux, cuy) in 512x224 space
        lower_center = ransac_params['lower_center']  # (clx, cly) in 512x224 space
        upper_radius = ransac_params['upper_radius']  # ru in 512x224 space
        lower_radius = ransac_params['lower_radius']  # rl in 512x224 space
        
        # Scale RANSAC parameters to main image coordinates
        cux_main = upper_center[0] * scale_x + x1
        cuy_main = upper_center[1] * scale_y + y1
        clx_main = lower_center[0] * scale_x + x1
        cly_main = lower_center[1] * scale_y + y1
        ru_main = upper_radius * scale_y
        rl_main = lower_radius * scale_y
        
        # Get x boundaries in resized space, then scale to main image
        x_min_resized = min(xs_resized)
        x_max_resized = max(xs_resized)
        x_min_main = int(x_min_resized * scale_x + x1)
        x_max_main = int(x_max_resized * scale_x + x1)
        
        h_main, w_main = main_image.shape[:2]
        
        # Draw predicted points (scaled to main image)
        for j, x_resized in enumerate(xs_resized):
            if j >= len(upper_y) or j >= len(lower_y):
                continue
            if np.isnan(upper_y[j]) or np.isnan(lower_y[j]):
                continue
            x_main = int(x_resized * scale_x + x1)
            uy_main = int(upper_y[j] * scale_y + y1)
            ly_main = int(lower_y[j] * scale_y + y1)
            
            # Draw upper point (green circle)
            cv2.circle(overlay, (x_main, uy_main), 3, (0, 255, 0), -1)
            # Draw lower point (red cross)
            cv2.drawMarker(overlay, (x_main, ly_main), (0, 0, 255), 
                          markerType=cv2.MARKER_CROSS, markerSize=8, thickness=2)
            
            # Draw confidence values if available and overlay is enabled
            if self.show_overlay:
                # Upper point confidence
                if upper_conf is not None and j < len(upper_conf):
                    conf_text = f"{upper_conf[j]:.2f}"
                    # Position text above the point
                    text_pos = (x_main - 15, uy_main - 8)
                    cv2.putText(overlay, conf_text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 
                               0.3, (0, 255, 0), 1, cv2.LINE_AA)
                
                # Lower point confidence
                if lower_conf is not None and j < len(lower_conf):
                    conf_text = f"{lower_conf[j]:.2f}"
                    # Position text below the point
                    text_pos = (x_main - 15, ly_main + 12)
                    cv2.putText(overlay, conf_text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 
                               0.3, (0, 0, 255), 1, cv2.LINE_AA)
                
                # Draw horizontal bell curves (rotated 90 deg) showing confidence distribution
                # Position curves next to the confidence text
                # Upper heatmap bell curve
                if upper_heatmap is not None and j < upper_heatmap.shape[0]:
                    # Position curve to the right of the confidence text
                    curve_x = x_main + 10  # Offset to the right of confidence text
                    try:
                        self._draw_horizontal_bell_curve(
                            overlay, curve_x, uy_main,
                            upper_heatmap[j, :], scale_y, y1,
                            (0, 255, 0), max_width=20, curve_length=30
                        )
                    except Exception as e:
                        print(f"[WARN] Failed to draw upper bell curve: {e}")
                
                # Lower heatmap bell curve
                if lower_heatmap is not None and j < lower_heatmap.shape[0]:
                    # Position curve to the right of the confidence text
                    curve_x = x_main + 10  # Offset to the right of confidence text
                    try:
                        self._draw_horizontal_bell_curve(
                            overlay, curve_x, ly_main,
                            lower_heatmap[j, :], scale_y, y1,
                            (0, 0, 255), max_width=20, curve_length=30
                        )
                    except Exception as e:
                        print(f"[WARN] Failed to draw lower bell curve: {e}")
        
        # Draw curved bounding box: lines through the actual points
        # Upper edge: line connecting upper points
        # Lower edge: line connecting lower points
        # Left/right: vertical lines at the leftmost/rightmost points
        
        box_color = (0, 255, 255)  # Cyan
        thickness = 2
        
        # Collect valid upper and lower points (scaled to main image)
        upper_points_main = []
        lower_points_main = []
        
        for j, x_resized in enumerate(xs_resized):
            if j >= len(upper_y) or j >= len(lower_y):
                continue
            if np.isnan(upper_y[j]) or np.isnan(lower_y[j]):
                continue
            
            x_main = int(x_resized * scale_x + x1)
            uy_main = int(upper_y[j] * scale_y + y1)
            ly_main = int(lower_y[j] * scale_y + y1)
            
            upper_points_main.append((x_main, uy_main))
            lower_points_main.append((x_main, ly_main))
        
        # Sort points by x coordinate
        upper_points_main.sort(key=lambda p: p[0])
        lower_points_main.sort(key=lambda p: p[0])
        
        # Draw upper edge: line connecting upper points
        if len(upper_points_main) > 1:
            upper_pts = np.array(upper_points_main, dtype=np.int32)
            cv2.polylines(overlay, [upper_pts], isClosed=False, color=box_color, thickness=thickness)
        
        # Draw lower edge: line connecting lower points
        if len(lower_points_main) > 1:
            lower_pts = np.array(lower_points_main, dtype=np.int32)
            cv2.polylines(overlay, [lower_pts], isClosed=False, color=box_color, thickness=thickness)
        
        # Draw left vertical line: from leftmost upper point to leftmost lower point
        if len(upper_points_main) > 0 and len(lower_points_main) > 0:
            left_upper = upper_points_main[0]  # Leftmost upper point
            left_lower = lower_points_main[0]   # Leftmost lower point
            cv2.line(overlay, (left_upper[0], left_upper[1]), (left_lower[0], left_lower[1]), 
                    color=box_color, thickness=thickness)
        
        # Draw right vertical line: from rightmost upper point to rightmost lower point
        if len(upper_points_main) > 0 and len(lower_points_main) > 0:
            right_upper = upper_points_main[-1]  # Rightmost upper point
            right_lower = lower_points_main[-1]  # Rightmost lower point
            cv2.line(overlay, (right_upper[0], right_upper[1]), (right_lower[0], right_lower[1]), 
                    color=box_color, thickness=thickness)
        
        return overlay

    def process_image(self, image_np, predict_class=False, predict_yolo=False, use_new_pipeline=False):
        """
        Process image through the pipeline.
        
        Args:
            image_np: Input image as numpy array (BGR format)
            predict_class: Whether to run classification (uses new pipeline)
            predict_yolo: Whether to run YOLO detection (independent, not used in CNN pipeline)
            use_new_pipeline: Whether to use new pipeline (always True now, kept for compatibility)
        
        Returns:
            Dictionary with results containing:
                - 'class_prediction': int (0=OK, 1=Short)
                - 'classification_result': dict with prediction details
                - 'yolo_detections': dict with YOLO detections
                - 'overlay_with_points': numpy array with overlay
                - 'od_bbox': tuple (x1, y1, x2, y2)
                - 'cnn_input_img': unwrapped strip (for debug panel)
                - 'cnn_input_img_np': resized crop with overlay (for debug panel)
        """
        results = {
            'class_prediction': None,
            'classification_result': None,
            'yolo_detections': None,
            'overlay_with_points': None,
            'od_bbox': None,
        }
        
        if self.backend == Backend.TORCH:
            # NEW PIPELINE: OD Cropper -> Heatmap Point Predictor -> RANSAC -> Unwrap -> Strip Classifier
            if predict_class:
                pipeline_start = time.perf_counter()
                print(f"[INFO] Running new pipeline: OD Cropper -> Heatmap -> RANSAC -> Strip Classifier")
                
                # Step 1: Predict OD bounding box using OD Cropper
                t0 = time.perf_counter()
                try:
                    od_bbox = self.od_cropper.predict_bbox(image_np)
                    results['od_bbox'] = od_bbox
                    t1 = time.perf_counter()
                    print(f"[TIMING] OD Cropper: {(t1-t0)*1000:.2f}ms, bbox: {od_bbox}")
                except Exception as e:
                    print(f"[ERROR] OD Cropper failed: {e}")
                    return results
                
                # Step 2: Crop OD region
                t0 = time.perf_counter()
                x1, y1, x2, y2 = od_bbox
                x1, y1 = max(0, x1), max(0, y1)
                x2 = min(image_np.shape[1], x2)
                y2 = min(image_np.shape[0], y2)
                
                if x2 <= x1 or y2 <= y1:
                    print(f"[WARN] Invalid OD bbox: ({x1}, {y1}, {x2}, {y2})")
                    return results
                
                od_crop = image_np[y1:y2, x1:x2].copy()
                
                if od_crop.size == 0 or od_crop.shape[0] == 0 or od_crop.shape[1] == 0:
                    print(f"[WARN] Empty OD crop: shape {od_crop.shape}")
                    return results
                
                # Step 3: Resize to 512x224 for point prediction
                od_resized = cv2.resize(od_crop, (512, 224), interpolation=cv2.INTER_LINEAR)
                results['yolo_crop_resized'] = od_resized.copy()  # For debug panel
                t1 = time.perf_counter()
                print(f"[TIMING] Crop + Resize: {(t1-t0)*1000:.2f}ms")
                
                # Step 4: Predict edge points using heatmap predictor
                t0 = time.perf_counter()
                try:
                    # Get points, confidence values, and full heatmaps
                    pred_result = self.heatmap_point_predictor.predict(
                        od_resized, return_confidence=True, return_heatmap=True
                    )
                    upper_y, lower_y, upper_conf, lower_conf, upper_heatmap, lower_heatmap = pred_result
                    # Store confidence values and heatmaps for overlay
                    results['upper_conf'] = upper_conf
                    results['lower_conf'] = lower_conf
                    results['upper_heatmap'] = upper_heatmap  # Shape: [num_columns, img_h]
                    results['lower_heatmap'] = lower_heatmap  # Shape: [num_columns, img_h]
                    # Debug: show how many points passed threshold
                    threshold = self.heatmap_point_predictor.threshold
                    num_upper_accepted = np.sum(~np.isnan(upper_y))
                    num_lower_accepted = np.sum(~np.isnan(lower_y))
                    print(f"[DEBUG] Heatmap threshold: {threshold:.3f}, accepted {num_upper_accepted}/{len(upper_y)} upper points, {num_lower_accepted}/{len(lower_y)} lower points")
                    if num_upper_accepted < len(upper_y) or num_lower_accepted < len(lower_y):
                        print(f"[DEBUG] Some points rejected: upper_conf range [{np.min(upper_conf):.3f}, {np.max(upper_conf):.3f}], lower_conf range [{np.min(lower_conf):.3f}, {np.max(lower_conf):.3f}]")
                    xs = self.heatmap_point_predictor.get_column_positions()
                    t1 = time.perf_counter()
                    print(f"[TIMING] Heatmap Point Predictor: {(t1-t0)*1000:.2f}ms")
                    
                    # Log confidence statistics (only occasionally to reduce spam)
                    # valid_upper_conf = upper_conf[~np.isnan(upper_y)]
                    # valid_lower_conf = lower_conf[~np.isnan(lower_y)]
                    # if len(valid_upper_conf) > 0:
                    #     print(f"[INFO] Upper edge confidence: min={valid_upper_conf.min():.3f}, max={valid_upper_conf.max():.3f}, mean={valid_upper_conf.mean():.3f}")
                    # if len(valid_lower_conf) > 0:
                    #     print(f"[INFO] Lower edge confidence: min={valid_lower_conf.min():.3f}, max={valid_lower_conf.max():.3f}, mean={valid_lower_conf.mean():.3f}")
                    
                    # Verify point order: upper_y should be smaller (above) than lower_y
                    valid_upper = upper_y[~np.isnan(upper_y)]
                    valid_lower = lower_y[~np.isnan(lower_y)]
                    if len(valid_upper) > 0 and len(valid_lower) > 0:
                        avg_upper = np.mean(valid_upper)
                        avg_lower = np.mean(valid_lower)
                        if avg_upper > avg_lower:
                            print(f"[WARN] Point predictor may have swapped upper/lower: avg_upper={avg_upper:.1f} > avg_lower={avg_lower:.1f}")
                            upper_y, lower_y = lower_y, upper_y
                            print(f"[INFO] Swapped upper and lower points")
                    
                    results['point_predictions'] = {
                        'upper_y': upper_y,
                        'lower_y': lower_y,
                        'xs': xs
                    }
                except Exception as e:
                    print(f"[ERROR] Heatmap point prediction failed: {e}")
                    import traceback
                    traceback.print_exc()
                    return results
                
                # Step 5: Fit RANSAC and unwrap
                t0 = time.perf_counter()
                ransac_params = None
                unwrapped_strip = None
                try:
                    unwrapped_strip, ransac_params = self._unwrap_with_band_mask(
                        od_resized, xs, upper_y, lower_y, out_h=224, out_w=512
                    )
                    results['unwrapped_strip'] = unwrapped_strip
                    results['ransac_params'] = ransac_params
                    t1 = time.perf_counter()
                    print(f"[TIMING] RANSAC + Unwrap: {(t1-t0)*1000:.2f}ms")
                except Exception as e:
                    import traceback
                    print(f"[WARN] Failed to unwrap strip: {e}")
                    traceback.print_exc()
                    # Still try to create ransac_params for overlay even if unwrap fails
                    try:
                        if geom is None:
                            raise ImportError("geom module not available")
                        upper_pts = [(float(xs[i]), float(upper_y[i])) for i in range(len(xs)) if not np.isnan(upper_y[i])]
                        lower_pts = [(float(xs[i]), float(lower_y[i])) for i in range(len(xs)) if not np.isnan(lower_y[i])]
                        fu = geom.fit_circle_ransac(upper_pts)
                        fl = geom.fit_circle_ransac(lower_pts)
                        if fu and fl:
                            (cux, cuy), ru, _ = fu
                            (clx, cly), rl, _ = fl
                            ransac_params = {
                                'upper_center': (cux, cuy),
                                'upper_radius': ru,
                                'lower_center': (clx, cly),
                                'lower_radius': rl,
                                'band_mask': None,
                                'xs': xs,
                                'upper_y': upper_y,
                                'lower_y': lower_y
                            }
                            print(f"[INFO] Created ransac_params from fallback RANSAC fitting")
                    except Exception as e2:
                        print(f"[WARN] Failed to create ransac_params for overlay: {e2}")
                
                # Create overlay on 512x224 resized crop (for debug panel)
                # Always set cnn_input_img_np, but add overlay if show_overlay is enabled
                print(f"[DEBUG] show_overlay={self.show_overlay}, ransac_params is {'not None' if ransac_params is not None else 'None'}")
                if self.show_overlay and ransac_params is not None:
                    try:
                        print(f"[DEBUG] Creating RANSAC overlay on 512x224 image...")
                        resized_overlay = self._create_ransac_overlay_on_resized(od_resized.copy(), ransac_params)
                        results['cnn_input_img_np'] = resized_overlay  # Overlay on 512x224 for debug panel
                        print(f"[INFO] ✓ Created RANSAC overlay on 512x224 image (show_overlay=True)")
                    except Exception as e:
                        print(f"[WARN] Failed to create RANSAC overlay on resized image: {e}")
                        import traceback
                        traceback.print_exc()
                        results['cnn_input_img_np'] = od_resized.copy()  # Fallback to original
                else:
                    results['cnn_input_img_np'] = od_resized.copy()  # Original resized crop
                    if self.show_overlay and ransac_params is None:
                        print(f"[WARN] show_overlay=True but ransac_params is None - cannot draw RANSAC circles")
                
                # Step 6: Create overlay on main image
                t0 = time.perf_counter()
                if ransac_params is not None:
                    try:
                        # Get confidence values and heatmaps if available
                        upper_conf = results.get('upper_conf')
                        lower_conf = results.get('lower_conf')
                        upper_heatmap = results.get('upper_heatmap')
                        lower_heatmap = results.get('lower_heatmap')
                        overlay = self._create_overlay_with_points_and_ransac(
                            image_np, od_bbox, xs, upper_y, lower_y, ransac_params,
                            upper_conf=upper_conf, lower_conf=lower_conf,
                            upper_heatmap=upper_heatmap, lower_heatmap=lower_heatmap
                        )
                        results['overlay_with_points'] = overlay
                        t1 = time.perf_counter()
                        print(f"[TIMING] Overlay creation: {(t1-t0)*1000:.2f}ms")
                    except Exception as e:
                        import traceback
                        print(f"[ERROR] Failed to create overlay: {e}")
                        traceback.print_exc()
                
                # Step 7: Classify unwrapped strip
                t0 = time.perf_counter()
                if unwrapped_strip is not None:
                    try:
                        classification_result = self.strip_classifier.predict(unwrapped_strip)
                        results['class_prediction'] = classification_result['class_id']
                        results['classification_result'] = classification_result
                        results['cnn_input_img'] = unwrapped_strip  # For debug panel
                        t1 = time.perf_counter()
                        print(f"[TIMING] Strip Classifier: {(t1-t0)*1000:.2f}ms, prediction: {classification_result['prediction']} (conf: {classification_result['confidence']:.3f})")
                    except Exception as e:
                        import traceback
                        print(f"[ERROR] Failed to classify unwrapped strip: {e}")
                        traceback.print_exc()
                else:
                    print(f"[WARN] Cannot run strip classifier: unwrapped_strip is None")
                
                pipeline_end = time.perf_counter()
                total_time = (pipeline_end - pipeline_start) * 1000
                print(f"[TIMING] Total pipeline time: {total_time:.2f}ms ({1000/total_time:.1f} FPS)")

            # YOLO-only detection (completely independent, not used in CNN pipeline)
            if predict_yolo:
                img_t = torch.from_numpy(image_np).to(self.torch_device)
                if img_t.ndim == 3 and img_t.shape[-1] in (3, 4):
                    img_t = img_t.permute(2, 0, 1).contiguous()
                detections = self.yolo_model.perform_detection(img_t)
                results['yolo_detections'] = detections
                print(f"[INFO] YOLO detections: {len(detections.get('boxes', []))} boxes found")

        else:
            raise NotImplementedError("process_image only supports TORCH backend currently.")

        return results
