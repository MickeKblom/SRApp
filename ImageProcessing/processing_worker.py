# Acquisition/processing_worker.py
import time
import numpy as np
import torch
from PySide6.QtCore import QObject, Signal, Slot
from ImageProcessing.inference import ImageInferencePipeline
from types_shared import FramePacket, ProcessFlags, ProcessedResult
from device_detect import auto_device



class ProcessingWorker(QObject):
    ready = Signal()
    error = Signal(str)
    processed = Signal(object)  # ProcessedResult

    def __init__(self, od_cropper_path, heatmap_point_predictor_path, strip_classifier_path, yolo_model_path, warmup=True, force_cpu=False, use_onnx=False, show_overlay=False):
        super().__init__()
        self.device_cfg = auto_device(force_cpu=force_cpu)
        self._od_cropper_path = od_cropper_path
        self._heatmap_point_predictor_path = heatmap_point_predictor_path
        self._strip_classifier_path = strip_classifier_path
        self._yolo_path = yolo_model_path
        self._warmup = warmup
        self._use_onnx = use_onnx
        self._show_overlay = show_overlay
        self._pipeline = None
        self._live_running = False  # drop-policy flag
        self._cnn_params = {
            "cnn_threshold": None,  # None => use checkpoint default
            "debug_show_inputs": False,
        }

    @Slot()
    def initialize(self):
        try:
            # Log device configuration
            device_info = f"{self.device_cfg.backend.value} on {self.device_cfg.device}"
            print(f"[INFO] Initializing inference pipeline: {device_info}")
            
            # Initialize models ON THIS THREAD (critical for GPU contexts)
            self._pipeline = ImageInferencePipeline(
                od_cropper_path=self._od_cropper_path,
                heatmap_point_predictor_path=self._heatmap_point_predictor_path,
                strip_classifier_path=self._strip_classifier_path,
                yolo_model_path=self._yolo_path,
                device_cfg=self.device_cfg,
                use_onnx=self._use_onnx,
                show_overlay=self._show_overlay
            )

            if self._warmup:
                # Warm-up to load kernels/JIT and reduce first-frame latency
                print("[INFO] Warming up models (first inference may be slower)...")
                dummy = np.zeros((640, 640, 3), dtype=np.uint8)
                _ = self._pipeline.process_image(
                    dummy, predict_class=False, predict_yolo=False
                )
                print("[INFO] Warm-up complete")
            
            # Log final device status
            if hasattr(self._pipeline, 'torch_device'):
                print(f"[INFO] Pipeline ready - using device: {self._pipeline.torch_device}")
            self.ready.emit()
        except Exception as e:
            self.error.emit(f"Pipeline init failed: {e}")

    @Slot(object, object)
    def process(self, frame_packet: FramePacket, flags: ProcessFlags):
        if self._pipeline is None:
            self.error.emit("Pipeline not initialized.")
            return

        # Live mode: drop if already computing
        if flags.live and self._live_running:
            return

        self._live_running = True
        t0 = time.perf_counter()
        try:
            results = self._pipeline.process_image(
                frame_packet.image,
                predict_class=flags.predict_class,
                predict_yolo=flags.predict_yolo,
                use_new_pipeline=True,  # Always use new pipeline for CNN classification
            )

            overlay = frame_packet.image.copy()
            
            # Use new pipeline overlay if available
            if results.get('overlay_with_points') is not None:
                overlay = results['overlay_with_points']
                print(f"[INFO] Using new pipeline overlay with points and RANSAC circles")
            else:
                # Show YOLO detections if available
                if results.get('yolo_detections') is not None:
                    overlay = self._pipeline.yolo_model.create_detections_overlay(
                        overlay, results['yolo_detections']
                    )

            # If debug enabled, attach CNN inputs for the right-side panel
            if self._cnn_params.get("debug_show_inputs"):
                try:
                    # Only set cnn_input_img_np if it doesn't already exist (e.g., with overlay)
                    # The overlay is set in inference.py when show_overlay=True
                    if results.get('cnn_input_img_np') is None:
                        # Prefer explicit NP images when available
                        if results.get('yolo_crop_resized') is not None:
                            ycrop = results['yolo_crop_resized']
                            if isinstance(ycrop, torch.Tensor):
                                ycrop = ycrop.detach().cpu().numpy()
                            results['cnn_input_img_np'] = ycrop
                        elif results.get('cnn_input_img') is not None:
                            # Fallback to classifier tensor image
                            dbg_img = (results['cnn_input_img'].clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
                            results['cnn_input_img_np'] = dbg_img

                    if results.get('unwrapped_strip') is not None:
                        uw = results['unwrapped_strip']
                        if isinstance(uw, torch.Tensor):
                            uw = uw.detach().cpu().numpy()
                        results['cnn_input_mask_np'] = uw
                    elif results.get('cnn_input_mask') is not None:
                        # Fallback to boolean mask visualization
                        dbg_mask = (results['cnn_input_mask'] > 0).to(torch.uint8).cpu().numpy()
                        results['cnn_input_mask_np'] = dbg_mask
                except Exception:
                    pass

            t1 = time.perf_counter()
            proc_ms = int((t1 - t0) * 1000) 

            out = ProcessedResult(
                raw_bgr=frame_packet.image,
                overlay_bgr=overlay,
                results=results,
                acq_ms=frame_packet.acq_ms,
                proc_ms=proc_ms,
                frame_id=frame_packet.frame_id,
            )
            self.processed.emit(out)
        except Exception as e:
            self.error.emit(f"Inference failed: {e}")
        finally:
            self._live_running = False

    @Slot()
    def shutdown(self):
        # If your frameworks require explicit cleanup, do it here.
        pass

    @Slot(dict)
    def update_cnn_params(self, params: dict):
        self._cnn_params.update(params or {})
        # Apply threshold override to classifier if provided
        try:
            thr = self._cnn_params.get("cnn_threshold", None)
            if thr is not None and self._pipeline is not None:
                self._pipeline.strip_classifier.threshold = float(thr)
        except Exception:
            pass
        
        # Apply heatmap threshold override if provided
        try:
            heatmap_thr = self._cnn_params.get("heatmap_threshold", None)
            if heatmap_thr is not None and self._pipeline is not None:
                self._pipeline.heatmap_point_predictor.threshold = float(heatmap_thr)
                print(f"[INFO] Heatmap threshold updated to: {heatmap_thr:.3f}")
        except Exception:
            pass