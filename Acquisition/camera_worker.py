# camera_worker.py
import time
from itertools import count
import numpy as np
from PySide6.QtCore import QObject, Signal, Slot, QTimer, Qt
import imagingcontrol4 as im4

from types_shared import FramePacket
from ImageProcessing.image_utils import crop_to_square_gpu


class CameraWorker(QObject):
    ready = Signal()
    error = Signal(str)
    frame_captured = Signal(object)  # FramePacket

    def __init__(self, width: int = 640, height: int = 640, exposure_us: int = 29000, timeout_ms: int = 1000, serial: str = None, gain: int = 0):
        super().__init__()
        self.width = width
        self.height = height
        self.exposure_us = exposure_us
        self.gain = gain
        self.serial = serial  # Not used on Windows, but kept for interface compatibility
        self.timeout = timeout_ms

        self._grabber = None
        self._sink = None
        self._id_counter = count(1)
    
    def _emit_error(self, message: str) -> None:
        """Helper method to emit error signal (matches tiscam interface)."""
        self.error.emit(message)

    @Slot()
    def initialize(self):
        try:
            im4.Library.init()
            grabber = im4.Grabber()
            devices = im4.DeviceEnum.devices()
            if not devices:
                raise RuntimeError("No camera devices found.")
            
            # If serial is provided, try to find device by serial
            device_to_use = devices[0]
            if self.serial:
                for dev in devices:
                    if hasattr(dev, 'serial') and dev.serial == self.serial:
                        device_to_use = dev
                        break
            
            grabber.device_open(device_to_use)
            pm = grabber.device_property_map
            pm.set_value(im4.PropId.PIXEL_FORMAT, im4.PixelFormat.BGR8)
            # Use higher resolution for better quality, then crop to square (matching tiscam behavior)
            # Set to 1920x1080 if supported, otherwise use requested size
            try:
                pm.set_value(im4.PropId.WIDTH, 1920)
                pm.set_value(im4.PropId.HEIGHT, 1080)
            except Exception:
                # Fallback to requested size if 1920x1080 not supported
                pm.set_value(im4.PropId.WIDTH, self.width)
                pm.set_value(im4.PropId.HEIGHT, self.height)
            
            # Configure exposure
            pm.set_value(im4.PropId.EXPOSURE_TIME, self.exposure_us)
            
            # Configure gain if provided
            if self.gain > 0:
                try:
                    # Disable auto gain
                    if 'GainAuto' in pm:
                        gain_auto_prop = pm['GainAuto']
                        gain_auto_prop.value = False
                    # Set manual gain
                    if 'Gain' in pm:
                        gain_prop = pm['Gain']
                        gain_prop.value = int(self.gain)
                except Exception as e:
                    print(f"[WARN] Could not set gain during initialization: {e}")
            
            sink = im4.SnapSink()
            grabber.stream_setup(sink, setup_option=im4.StreamSetupOption.ACQUISITION_START)

            self._grabber = grabber
            self._sink = sink
            self.ready.emit()
        except Exception as e:
            self._emit_error(f"Camera init failed: {e}")

    @Slot()
    def capture_frame(self):
        """Blocking snap in camera thread; emits FramePacket."""
        if not self._sink:
            self._emit_error("Camera not initialized.")
            return
        t0 = time.perf_counter()
        frame = self._sink.snap_single(self.timeout)
        t1 = time.perf_counter()
        if frame:
            # Detach from SDK's memory to pass to other threads
            img = frame.numpy_wrap().copy()
            
            # Crop to 640x640 using GPU acceleration (matching tiscam behavior)
            img_cropped = crop_to_square_gpu(img, target_size=640)
            
            acq_ms = int((t1 - t0) * 1000)
            packet = FramePacket(image=img_cropped, acq_ms=acq_ms, frame_id=next(self._id_counter))
            self.frame_captured.emit(packet)
        else:
            self._emit_error("Snap timeout.")

    @Slot(int)
    def set_exposure(self, exposure_us: int):
        """Set camera exposure time in microseconds."""
        try:
            if self._grabber is None:
                self._emit_error("Camera not initialized.")
                return
            print(f"[INFO] Setting exposure to {exposure_us} µs")
            pm = self._grabber.device_property_map
            # Disable auto exposure
            if 'Exposure_Auto' in pm:
                exposure_auto_prop = pm['Exposure_Auto']
                exposure_auto_prop.value = False
            elif 'ExposureAuto' in pm:
                exposure_auto_prop = pm['ExposureAuto']
                exposure_auto_prop.value = False
            # Set exposure time
            if 'ExposureTime' in pm:
                exposure_time_prop = pm['ExposureTime']
                exposure_time_prop.value = int(exposure_us)
            elif 'Exposure_Time' in pm:
                exposure_time_prop = pm['Exposure_Time']
                exposure_time_prop.value = int(exposure_us)
            else:
                # Try using PropId enum
                pm.set_value(im4.PropId.EXPOSURE_TIME, int(exposure_us))
            self.exposure_us = int(exposure_us)
            print(f"[INFO] Exposure set successfully to {exposure_us} µs")
        except Exception as e:
            error_msg = f"Failed to set exposure: {e}"
            print(f"[ERROR] {error_msg}")
            self._emit_error(error_msg)

    @Slot(int)
    def set_gain(self, gain: int):
        """Set camera gain (if supported by device)."""
        try:
            if self._grabber is None:
                self._emit_error("Camera not initialized.")
                return
            pm = self._grabber.device_property_map
            # Some devices use 'GainAuto' - disable auto and set manual gain
            if 'GainAuto' in pm:
                gain_auto_prop = pm['GainAuto']
                gain_auto_prop.value = False
            elif 'Gain_Auto' in pm:
                gain_auto_prop = pm['Gain_Auto']
                gain_auto_prop.value = False
            # Try to set gain if the property exists
            if 'Gain' in pm:
                gain_prop = pm['Gain']
                gain_prop.value = int(gain)
            else:
                # Gain might not be available on all cameras, so don't raise error
                print(f"[WARN] Could not set gain to {gain}; property may not be available")
                return
            self.gain = int(gain)
        except Exception as e:
            # Gain may not be supported by all devices - log but don't error
            self._emit_error(f"Failed to set gain: {e}")

    @Slot()
    def shutdown(self):
        """Shutdown camera and cleanup resources."""
        try:
            if self._grabber:
                try:
                    self._grabber.stream_stop()
                except Exception:
                    pass
                try:
                    self._grabber.device_close()
                except Exception:
                    pass
            im4.Library.close()
        except Exception:
            pass