import cv2
import numpy as np


def resize_tactile_image(frame: np.ndarray, image_size: int, *, color_order: str = "RGB") -> np.ndarray:
    """Return CHW RGB uint8; identical preprocessing for training and inference."""
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
        raise ValueError("Tactile frame must be a nonempty HWC uint8 image with three channels")
    if color_order not in ("RGB", "BGR"):
        raise ValueError("color_order must be RGB or BGR")
    resized = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
    if color_order == "BGR":
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(resized.transpose(2, 0, 1))
