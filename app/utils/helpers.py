import cv2
import numpy as np
import base64
from PIL import Image
from io import BytesIO


def numpy_to_base64(img_array: np.ndarray) -> str:
    """Convert a BGR numpy array to a base64-encoded JPEG string."""
    _, buffer = cv2.imencode(".jpg", img_array, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buffer).decode("utf-8")


def base64_to_pil(b64_string: str) -> Image.Image:
    """Convert a base64-encoded image string to a PIL Image."""
    # Strip data URI prefix if present
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    img_data = base64.b64decode(b64_string)
    return Image.open(BytesIO(img_data)).convert("RGB")


def pil_to_base64(image: Image.Image, format: str = "JPEG") -> str:
    """Convert a PIL Image to a base64-encoded string."""
    buffer = BytesIO()
    image.save(buffer, format=format, quality=85)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
